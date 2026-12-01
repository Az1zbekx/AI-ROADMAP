# 3-dars — GPU, VRAM va Parallel Hisoblash (Parallel Computing)

**Maqsad:** Grafik protsessor (GPU) nima ekanligini va u CPU'dan qanday tubdan farq qilishini, **parallel hisoblash** nima uchun sun'iy intellekt (AI) inqilobiga sabab bo'lganini, **VRAM** (GPU xotirasi) qanday ishlashini, model hajmi va aniqlik formatlarini (**FP32, FP16, BF16, INT8**) hisoblashni hamda **Training (o'qitish)** va **Inference (foydalanish)** o'rtasidagi asosiy farqlarni chuqur va sodda tilda o'rganish.

---

## Kirish: Qanday qilib video o'yinlar uchun yaratilgan chip Sun'iy Intellekt yuragiga aylandi?

1 va 2-darslarda biz **CPU** (markaziy protsessor), **RAM** (tezkor xotira) va **SSD/HDD** (doimiy xotira) qanday hamkorlik qilishini o'rgandik. O'sha bilimlar bilan oddiy dasturlarni tushunish mumkin, lekin zamonaviy Sun'iy Intellekt — ChatGPT, Gemini, Midjourney, avtopilotlar va tibbiy tahlil modellari dunyosiga kirganingizda, sahnaga butunlay boshqa qahramon chiqadi: **GPU (Graphics Processing Unit)**.

Qiziq tarixiy fakt: 1990-yillarda va 2000-yillarning boshida GPU'lar sun'iy intellekt uchun emas, balki **3D video o'yinlarda chiroyli grafika chizish** uchun yaratilgan edi. O'yin ekranida millionlab nuqtalar (piksellar) bor va ularning har biri uchun soniyasiga $60$–$120$ marta rang, yorug'lik va soya hisoblanishi kerak edi. Oddiy CPU bu ishga ulgurmasdi. Shuning uchun muhandislar bir vaqtda minglab bir xil matematik amallarni baravar bajara oladigan chip — GPU'ni ixtiro qilishdi.

Keyinchalik, 2010-yillarda AI olimlari hayratlanarli bir narsani payqab qolishdi: **neyron tarmoqlarni o'qitishdagi matematika (matritsalarni ko'paytirish) 3D o'yinlardagi grafika matematikasiga nihoyatda o'xshash ekan!** 2012-yilda mashhur *AlexNet* neyron tarmog'i GPU yordamida o'qitilib, kompyuter ko'rishi musobaqasida rekord o'rnatganidan so'ng, zamonaviy Deep Learning inqilobi boshlandi.

Bugungi kunda AI muhandisi uchun GPU va VRAM qanday ishlashini tushunish — bu avtomobil poygachisi uchun dvigatel va yonilg'i bakini tushunish bilan barobardir. Keling, buni poydevordan boshlab, har bir detaligacha o'rganamiz.

---

## 1. GPU (Graphics Processing Unit) nima?

**GPU (Grafik protsessor)** — bu bir vaqtning o'zida **juda ko'p sonli operatsiyalarni parallel (baravar) bajarish** uchun maxsus loyihalashtirilgan protsessordir.

Dastlab u asosan kompyuter grafikasi (o'yinlar, 3D modellashtirish, video montaj) uchun ishlab chiqilgan bo'lsa-da, bugungi kunda quyidagi sohalarning ajralmas qismiga aylangan:
- **Chuqur o'qitish (Deep Learning) va Sun'iy intellekt (AI)**
- **Ilmiy hisoblashlar (Scientific Computing):** ob-havo bashorati, molekulalar va oqsillar tuzilishini modellashtirish, fizika simulyatsiyalari
- **Katta ma'lumotlar tahlili va tasvirlarni qayta ishlash**

---

### CPU vs GPU: Ular bir-biridan qanday farq qiladi?

Ko'pchilik yangi boshlovchilar shunday deb o'ylaydi: *"GPU — bu shunchaki CPU'ning kuchliroq turi"*. **Bu noto'g'ri!** CPU va GPU butunlay boshqacha falsafa va arxitektura asosida yaratilgan.

Keling, ikkita ajoyib hayotiy o'xshatish bilan ularning farqini bir umrga eslab qolaylik:

#### 1-o'xshatish: Poyga mashinasi vs Katta avtobuslar kolonnasi
- **CPU** — bu bir nechta (masalan, $8$ ta) **Formula-1 poyga mashinasi**. Ularning har biri nihoyatda tez, chaqqon, murakkab burilishlardan bemalol o'ta oladi. Agar siz $4$ ta odamni A nuqtadan B nuqtaga eng qisqa vaqtda (past *latency* bilan) yetkazmoqchi bo'lsangiz, CPU tengsizdir!
- **GPU** — bu **$100$ ta katta avtobus** (yoki $1000$ ta yuk mashinasi). Bitta avtobus poyga mashinasidek tez va chaqqon emas. Lekin agar sizga **$5\,000$ ta odamni** bir shahardan ikkinchi shaharga ko'chirish vazifasi berilsa, $8$ ta poyga mashinasi yuzlab marta borib-kelishi kerak bo'ladi; $100$ ta avtobus esa hammasini **bitta qatnovda** olib ketadi (yuqori *throughput*)!

#### 2-o'xshatish: Bosh professor vs Mingta talaba
- **CPU** — bu matematika bo'yicha **$8$ nafar buyuk professor**. Ularga eng murakkab, mantiqiy shartlarga to'la (`if / else`, turli yo'llarga tarmoqlanuvchi) masalalarni bersangiz, ular ajoyib tarzda hal qilishadi.
- **GPU** — bu ulkan auditoriyada o'tirgan **$5\,000$ nafar talaba**. Ularning har biri professorchalik murakkab mantiqiy qarorlar qabul qila olmasligi mumkin, lekin agar siz doskaga *"Hammangiz o'z varag'ingizdagi ikkita sonni ko'paytirib, natijani yozing!"* desangiz, $5\,000$ ta amal **bir soniya ichida** bajariladi!

Endi ushbu farqni texnik jadvalda umumlashtiramiz:

| Xususiyat | CPU (Markaziy protsessor) | GPU (Grafik protsessor) |
| :--- | :--- | :--- |
| **Asosiy maqsadi** | Keng turdagi universal vazifalar (Low Latency — past kechikish) | Yuqori o'tkazuvchanlikli parallel ishlar (High Throughput) |
| **Yadrolar tuzilishi** | **Kam sonli** ($4\text{–}128$ ta), lekin juda **murakkab va kuchli** yadrolar | **Minglab** ($1\,000\text{–}18\,000+$ ta) **kichikroq va soddaroq** hisoblash birliklari |
| **Kuchli tomoni** | Ketma-ket (sequential) va boshqaruv/mantiqqa boy (`if/else`, tarmoqlanish) ishlar | Bir-biriga o'xshash millionlab mustaqil matematik amallar |
| **Kesh va boshqaruv** | Chip maydonining katta qismi katta kesh (L1/L2/L3) va murakkab boshqaruv bloklariga ajratiladi | Chip maydonining katta qismi bevosita arifmetik hisoblash bloklariga (ALU / Tensor Cores) ajratiladi |
| **Tizimdagi roli** | Operatsion tizimni va butun kompyuterni muvofiqlashtiradi | Parallel ishlov berishga mos og'ir yuklamalarni tezlashtiradi |

### Oltin qoida: GPU hech qachon CPU o'rnini bosmaydi!

Ba'zilar *"Agar GPU shunchalik zo'r bo'lsa, kompyuterdan CPU'ni olib tashlab, faqat GPU qoldirsak bo'lmaydimi?"* deb so'rashadi. **Yo'q!**
- GPU mustaqil ravishda Windows yoki Linux operatsion tizimini ishga tushira olmaydi.
- GPU fayl tizimini boshqarmaydi, klaviatura/sichqoncha signallarini qayta ishlamaydi, tarmoq paketlarini tartibga solmaydi.
- GPU'ga qaysi ma'lumotni olish va qaysi amalni boshlash kerakligini aynan **CPU** aytib turadi.

Shuning uchun deyarli barcha GPU asosidagi tizimlarda (noutbukdan tortib eng katta AI superkompyuterlarigacha) **ham CPU, ham GPU birgalikda** ishlaydi: CPU — boshqaruvchi (*Host*), GPU — tezlashtiruvchi (*Device / Accelerator*).

---

## 2. Parallel hisoblash (Parallel Computing) nima?

**Parallel hisoblash (Parallel Computing)** — bu bitta katta vazifani bir-biriga bog'liq bo'lmagan ko'plab kichik amallarga bo'lib, ularni **bir vaqtning o'zida (baravar)** bajarish usulidir.

Buni tushunish uchun ikki xil vazifani solishtirib ko'ramiz:

1. **Ketma-ket vazifa (Sequential — parallel qilib bo'lmaydigan):**
   Tasavvur qiling, siz quyidagi zanjirni hisoblashingiz kerak:
   $$x_1 = 2, \quad x_2 = x_1^2 + 1, \quad x_3 = x_2^2 + 1, \quad \dots, \quad x_{1000} = x_{999}^2 + 1$$
   Bu yerda $x_3$ ni topish uchun albatta $x_2$ tayyor bo'lishini kutishingiz shart. $10\,000$ ta odamni olib kelsangiz ham, baribir bir kishi hisoblab bo'lishini qolganlari kutib o'tiradi. Bunday ishda **CPU** ustun!

2. **Parallel vazifa (Parallelizable — bemalol bo'linadigan):**
   Tasavvur qiling, sizda har birida **$1\,000\,000$ ta son** bor bo'lgan ikkita katta massiv (array) — $A$ va $B$ bor. Siz ularning mos elementlarini bir-biriga qo'shib, yangi $C$ massivini hosil qilmoqchisiz:
   $$C[i] = A[i] + B[i], \quad i = 0, 1, 2, \dots, 999\,999$$

   Diqqat qiling: $C[0]$ ni hisoblash ($A[0] + B[0]$) natijasi $C[500\,000]$ ni hisoblashga ($A[500\,000] + B[500\,000]$) **mutlaqo bog'liq emas!** Ular bir-birini kutishi shart emas!

### Bu $1\,000\,000$ ta qo'shish amalini CPU va GPU qanday bajaradi?

- **CPU yondashuvi:**
  CPU o'zining (masalan, $8$ ta) kuchli yadrosi va maxsus **vektor buyruqlari (SIMD — Single Instruction, Multiple Data, masalan AVX-512)** yordamida bir taktda bir nechta sonni guruhlab qo'sha oladi. Har bir yadro juda tez ishlaydi, lekin baribir millionta elementni bir nechta minglab kichik guruhlarga bo'lib, ketma-ket aylanib chiqishiga to'g'ri keladi.

- **GPU yondashuvi:**
  GPU minglab mustaqil hisoblash oqimlarini (threads) ishga tushiradi va ularga aytadi:
  - *1-oqim:* sen $A[0] + B[0]$ ni hisobla!
  - *2-oqim:* sen $A[1] + B[1]$ ni hisobla!
  - ...
  - *10\,000-oqim:* sen $A[9\,999] + B[9\,999]$ ni hisobla!
  Barcha mustaqil elementar amallar ommaviy tarzda **parallel** bajariladi.

### Muhim muhandislik haqiqati: "GPU har doim CPU'dan tezroq" degani EMAS!

Haqiqiy tezlik faqat chipdagi yadrolar soniga emas, balki **4 ta omilga** bog'liq:
1. **Vazifa hajmi va turi (Workload):** Agar siz atigi $100$ ta sonni qo'shmoqchi bo'lsangiz, CPU buni bir necha nanosekundda tugatadi. Agar shu $100$ ta sonni GPU'ga yuborsangiz, ma'lumotni RAM'dan VRAM'ga ko'chirish va GPU'ni ishga tushirish uchun ketgan vaqt hisob-kitobning o'zidan $100$ marta ko'p bo'lib ketadi! GPU faqat **katta hajmli** parallel ishlarda o'z kuchini ko'rsatadi.
2. **Ma'lumotlar harakati (Data Movement):** Ma'lumotni RAM'dan GPU xotirasiga ko'chirish vaqt oladi.
3. **Dasturiy ta'minot (Software):** Kod GPU'dan to'g'ri foydalanadigan kutubxonalar (masalan, PyTorch, CUDA) orqali yozilgan bo'lishi kerak. Oddiy Python `for` sikli GPU'da o'z-o'zidan tezlashib qolmaydi.
4. **Apparat ta'minoti (Hardware):** GPU'ning avlodi, xotira tezligi va CPU bilan aloqa kanali.

![GPU arxitekturasi, CPU va GPU farqlari hamda parallel hisoblash jarayoni](../images/3-lesson/1-rasm%20gpu.jpg)

---

## 3. Nima uchun GPU Sun'iy Intellekt (AI) uchun bunchalik muhim?

Keling, neyron tarmoqning "ichiga" qaraymiz. Ko'pchilik sun'iy intellektni qandaydir sirli va murakkab "sehrli miya" deb tasavvur qiladi. Aslida esa, eng zamonaviy ChatGPT yoki tasvir yaratuvchi model ham pastki darajada atigi bir necha xil **chiziqli algebra (matritsa va vektor) amallarini** milliardlab marta takrorlashdan iborat!

Chuqur o'qitish (Deep Learning) modellarida eng ko'p bajariladigan 4 ta asosiy matematik operatsiya:

### 1. Matritsalarni ko'paytirish (Matrix Multiplication — MatMul)
Neyron tarmoqning har bir qatlami (Linear / Dense layer) kirish ma'lumotlarini ($X$) modelning vaznlari ($W$) matritsasiga ko'paytirishdan iborat:
$$Y = X \cdot W + b$$
Agar $X$ va $W$ matritsalari o'lchami $4096 \times 4096$ bo'lsa, ularning ko'paytmasini topish uchun:
$$4096 \times 4096 \times 4096 \approx 68.7 \text{ milliard}$$
ta ko'paytirish va qo'shish amali kerak bo'ladi!
Eng ajoyib tomoni: natijaviy $Y$ matritsasining har bir katakchasi ($Y_{i,j}$) boshqa katakchalardan **mustaqil** hisoblanadi. Bu — parallel hisoblash uchun ideal vazifa! Zamonaviy AI GPU'larida (masalan, NVIDIA RTX, A100, H100) hatto faqat matritsa ko'paytirishga ixtisoslashgan maxsus **Tensor Cores** bloklari o'rnatilgan.

### 2. Vektor operatsiyalari (Vector Operations)
Aktivatsiya funksiyalari (masalan, $\text{ReLU}(x) = \max(0, x)$, $\text{GELU}$, $\text{Softmax}$), normalizatsiya (*LayerNorm*) va vektorlarni qo'shish — bularning hammasi millionlab sonlarga bir xil formulani parallel qo'llashni talab qiladi.

### 3. Konvolyutsiyalar (Convolutions)
Rasmlar va videolarni tushunadigan neyron tarmoqlar (CNN — Convolutional Neural Networks) rasm ustidan kichik filtr (oynacha) yurgizib, har bir qismdagi xususiyatlarni (chegaralar, shakllar, yuzlar) aniqlaydi. Millionlab piksellar ustida bunday filtrlarni bir vaqtning o'zida qo'llash GPU uchun juda oson.

### 4. Diqqat mexanizmi (Attention Operations)
Zamonaviy Katta Til Modellari (LLM — Transformer arxitekturasi) ning yuragi — **Self-Attention** mexanizmidir:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$
Ko'rib turibsizki, bu mashhur formula ham asosan katta $Q$ (Query), $K$ (Key) va $V$ (Value) matritsalarini ko'paytirish va ustidan `softmax` bajarishdan iborat! GPU aynan shunday operatsiyalarni chaqmoq tezligida hisoblash uchun yaratilgan.

---

### GPU qaysi AI vazifalarida ishlatiladi?
- **Neyron tarmoqlarni o'qitish (Training neural networks):** Kompyuterda CPU bilan haftalab yoki oylab ketadigan o'qitishni GPU soatlar yoki daqiqalarga qisqartiradi.
- **Katta til modellarini (LLMs) ishlatish:** Matn yozish, tarjima, kod generatsiyasi.
- **Tasvir va video generatsiyasi:** Diffusion modellari (Stable Diffusion, Midjourney, Sora kabi).
- **Kompyuter ko'rishi (Computer Vision):** Rasmlardan obyektlarni aniqlash (YOLO), tibbiy rentgen/MRT tahlili, avtopilot kameralari.
- **Ilmiy simulyatsiyalar:** Dorilar yaratish, iqlim modellashtirish, aerodinamika.

### Muhim eslatma: Har bir AI vazifasi ham kuchli GPU talab qilmaydi!
Yangi boshlovchilar ko'pincha *"Menda kuchli NVIDIA GPU yo'q, demak AI o'rgana olmayman"* deb tushkunlikka tushishadi. Bu mutlaqo noto'g'ri!
Quyidagi ishlar oddiy **CPU** da ham ajoyib va tez ishlaydi:
- Klassik mashinaviy o'qitish (Scikit-learn: Linear Regression, Logistic Regression, Random Forest, XGBoost/LightGBM kichik-o'rta jadvallarda).
- Ma'lumotlarni tozalash va tahlil qilish (Pandas, NumPy).
- Kichik o'quv neyron tarmoqlari (masalan, MNIST raqamlarini tanish).
- Bundan tashqari, katta modellar uchun bepul yoki arzon bulutli GPU'lar (Google Colab, Kaggle) mavjud.

---

## 4. VRAM — GPU xotirasi (Video Random Access Memory)

2-darsda biz CPU'ning ish stoli — **RAM** haqida gaplashdik. Endi tasavvur qiling: GPU soniyasiga trilliyonlab matematik amallarni bajara oladi. Agar GPU har safar ma'lumot olish uchun ona platadagi sekin yo'l (PCIe) orqali CPU'ning RAM'iga borib kelsa, u vaqtining $95\%$ qismini kutish bilan o'tkazib, butunlay samarasiz bo'lib qolardi!

Shuning uchun GPU'ning **o'zining yonida**, bevosita video karta platasining (yoki chip paketining) ichida o'ta tezkor maxsus xotira o'rnatiladi. Bu — **VRAM (Video RAM / GPU Memory)**!

### VRAM ichida nimalar saqlanadi?

Chuqur o'qitish (Deep Learning) paytida GPU ishlashi uchun kerak bo'lgan barcha faol ma'lumotlar aynan VRAM ichida turishi shart:
1. **Model vaznlari (Model Weights / Parameters):** Neyron tarmoqning barcha o'rgangan sonlari (koeffitsiyentlari).
2. **Kirish paketlari (Input Batches):** Ayni lahzada modelga berilayotgan ma'lumotlar guruhi (masalan, bir vaqtda $32$ ta rasm yoki $16$ ta matn matni).
3. **Oraliq aktivatsiyalar (Intermediate Activations):** Ma'lumot neyron tarmoqning har bir qatlamidan o'tganda hosil bo'ladigan oraliq natijalar. O'qitish paytida ular xatolikni orqaga uzatish (backpropagation) uchun vaqtincha saqlab turiladi.
4. **Gradiyentlar (Gradients):** O'qitish (training) paytida har bir vaznni qaysi tomonga va qanchaga o'zgartirish kerakligini ko'rsatuvchi hosilalar.
5. **Vaqtinchalik hisoblash ma'lumotlari (Temporary Buffers / Optimizer States / KV Cache):** Hisob-kitob jarayonida kutubxonalar (cuDNN, PyTorch) yaratadigan ishchi buferlar, optimizator holatlari (masalan, Adam optimizatori uchun qo'shimcha xotira) yoki LLM javob yozayotganda oldingi so'zlarni eslab turadigan **KV Cache**.

**Nima uchun VRAM hajmi AI'da eng muhim cheklov hisoblanadi?**
Chuqur o'qitishda aynan **VRAM hajmi** (masalan, $8 \text{ GB}$, $12 \text{ GB}$, $24 \text{ GB}$, $80 \text{ GB}$) sizning modelingiz va ishchi yuklamangiz **bitta GPU'ga sig'adimi yoki yo'qmi**, shuni hal qiladi!
Agar model va uning hisob-kitoblari $14 \text{ GB}$ xotira talab qilsa-yu, sizning GPU'ingizda atigi $8 \text{ GB}$ VRAM bo'lsa, PyTorch darhol har bir AI muhandisiga yaxshi tanish bo'lgan mashhur xatoni chiqarib to'xtaydi:
> `RuntimeError: CUDA out of memory (OOM)`

---

### RAM vs VRAM — Nima uchun ularni aralashtirib bo'lmaydi?

Yangi boshlovchilar ko'pincha so'rashadi: *"Mening kompyuterimda $32 \text{ GB}$ RAM bor, GPU'da esa $6 \text{ GB}$ VRAM bor. Nega $10 \text{ GB}$ lik AI modelim qolgan $4 \text{ GB}$ ni RAM'dan olib ishlayvermaydi?"*

Keling, **RAM** va **VRAM** o'rtasidagi 4 ta tub farqni ko'rib chiqamiz:

1. **Kimga tegishli va qayerda joylashgan?**
   - **RAM** — bu ona platada joylashgan, **CPU** va butun tizim uchun asosiy xotira.
   - **VRAM** — bu GPU chipining bevosita yonida joylashgan, faqat **GPU** uchun mahalliy (local) xotira.

2. **Tezlik (Bandwidth) osmon bilan yercha farq qiladi!**
   - Oddiy kompyuterdagi DDR4/DDR5 RAM bandwidth'i odatda **$40\text{–}90 \text{ GB/s}$** atrofida bo'ladi.
   - Zamonaviy GPU'lardagi VRAM (GDDR6, GDDR6X, GDDR7 yoki AI serverlaridagi **HBM3 / HBM3e — High Bandwidth Memory**) bandwidth'i **$300 \text{ GB/s}$ dan $3\,350 \text{ GB/s}$ ($3.35 \text{ TB/s}$!) gacha** yetadi!
   - Ya'ni VRAM oddiy RAM'dan **$10$ dan $40$ barobargacha tezroq!** Chunki minglab GPU yadrolarini "och qoldirmaslik" uchun xotira nihoyatda keng quvur orqali ma'lumot uzatishi shart.

3. **Avtomatik almashtirib bo'lmaydi (Not automatically interchangeable):**
   GPU o'z hisob-kitoblarini to'g'ridan-to'g'ri tizim RAM'ida bemalol bajara olmaydi (ba'zi maxsus yagona xotirali tizimlar — *Unified Memory*, masalan Apple Silicon Mac'lar bundan mustasno, ularda CPU va GPU bitta umumiy tezkor xotirani baham ko'radi). Standart PC va serverlarda esa RAM va VRAM alohida xotira maydonlaridir.

4. **RAM va VRAM o'rtasida ma'lumot ko'chirish vaqt oladi (PCIe Bottleneck):**
   RAM'dan VRAM'ga ma'lumot **PCIe** shina orqali ko'chiriladi (masalan, PCIe 4.0 x16 tezligi $\approx 32 \text{ GB/s}$). Bu VRAM'ning ichki tezligidan ($1\,000+ \text{ GB/s}$) o'nlab marta sekin! Shuning uchun agar model VRAM'ga sig'may qolib, qismlarini RAM'dan tinimsiz tashib o'qishga majbur bo'lsa (offloading), GPU tezligi keskin — ba'zan $10\text{–}50$ barobargacha tushib ketadi.

![AI uchun GPU operatsiyalari, VRAM tuzilishi va RAM bilan taqqoslanishi](../images/3-lesson/2-rasm.jpg)

---

## 5. GPU xotira hajmi va Model o'lchami (Amaliy hisob-kitoblar!)

Endi har bir AI muhandisi bilishi shart bo'lgan eng foydali va sodda matematik formulani o'rganamiz. Ushbu formula yordamida siz istalgan yangi chiqqan AI model (masalan, Llama-3 8B, Qwen 14B, Mistral 7B, Llama 70B) sizning GPU'ingizga sig'adimi yoki yo'qmi, **5 soniyada miyangizda hisoblay olasiz!**

### Asosiy formula

Neyron tarmoq "parametrlar" (weights) deb ataladigan sonlardan tashkil topgan.
- **1B** = $1 \text{ Billion} = 1\,000\,000\,000$ ($10^9$) ta parametr.

Modelning faqat vaznlarini saqlash uchun kerak bo'ladigan taxminiy VRAM hajmi:

$$\text{Xotira (Bayt)} = \text{Parametrlar soni} \times \text{Har bir parametr egallaydigan baytlar soni}$$

*(Eslatma: $1 \text{ bayt} = 8 \text{ bit}$. Demak, $16\text{-bitli}$ son $= 2 \text{ bayt}$, $32\text{-bitli}$ son $= 4 \text{ bayt}$, $8\text{-bitli}$ son $= 1 \text{ bayt}$, $4\text{-bitli}$ son $= 0.5 \text{ bayt}$.)*

### Misol 1: $1 \text{ milliard}$ ($1\text{B}$) parametrli model ($16\text{-bit}$ formatda)

Agar modelning $1\,000\,000\,000$ ta parametri bor bo'lsa va har bir parametr $16\text{-bit}$ ($2 \text{ bayt}$) formatda (masalan, FP16 yoki BF16) saqlansa:

$$1\,000\,000\,000 \times 2 \text{ bayt} = 2\,000\,000\,000 \text{ bayt} \approx 2 \text{ GB}$$

### Misol 2: Haqiqiy dunyodagi mashhur LLM modellari qancha VRAM talab qiladi?

Keling, mashhur **$8\text{B}$** ($8 \text{ milliard}$) va **$70\text{B}$** ($70 \text{ milliard}$) parametrli modellarning **faqat vaznlari** turli formatlarda qancha joy egallashini hisoblaymiz:

| Model o'lchami | FP32 ($4 \text{ bayt}$) | FP16 / BF16 ($2 \text{ bayt}$) | INT8 ($1 \text{ bayt}$) | INT4 ($0.5 \text{ bayt}$) |
| :--- | :--- | :--- | :--- | :--- |
| **$1\text{B}$ parametr** | $\approx 4 \text{ GB}$ | $\approx 2 \text{ GB}$ | $\approx 1 \text{ GB}$ | $\approx 0.5 \text{ GB}$ |
| **$7\text{B}$ parametr** | $\approx 28 \text{ GB}$ | $\approx 14 \text{ GB}$ | $\approx 7 \text{ GB}$ | $\approx 3.5 \text{ GB}$ |
| **$8\text{B}$ parametr** | $\approx 32 \text{ GB}$ | $\approx 16 \text{ GB}$ | $\approx 8 \text{ GB}$ | $\approx 4 \text{ GB}$ |
| **$70\text{B}$ parametr** | $\approx 280 \text{ GB}$ | $\approx 140 \text{ GB}$ | $\approx 70 \text{ GB}$ | $\approx 35 \text{ GB}$ |

Mana shu jadvalga bir qarab, darhol tushunasiz:
- Nima uchun $70\text{B}$ lik modelni FP16 formatda ($140 \text{ GB}$) hatto eng kuchli bitta $80 \text{ GB}$ li NVIDIA H100 GPU'ga ham sig'dirib bo'lmaydi (kamida $2$ ta $80 \text{ GB}$ li GPU kerak!).
- Nima uchun oddiy $8 \text{ GB}$ VRAM'li noutbukda $8\text{B}$ lik modelni FP16 ($16 \text{ GB}$) da ishlatib bo'lmaydi, lekin uni **INT4** ($4 \text{ GB}$) ga siqib (kvantlash orqali) bemalol ishga tushirish mumkin!

---

### DIQQAT: Vaznlar hajmi — bu faqat aysbergning uchi!

Yuqoridagi raqamlar ($1\text{B} \approx 2 \text{ GB}$) **faqat model vaznlarining o'zi** uchun. Real ish paytida VRAM'da vaznlardan tashqari yana ko'p narsa turishi kerak!

#### 1. Inference (foydalanish) paytida:
Vaznlardan tashqari qo'shimcha **$\approx 20\%$** (yoki uzun kontekstli chatlarda undan ham ko'proq) xotira kerak bo'ladi:
- Oraliq aktivatsiyalar va vaqtinchalik buferlar;
- **KV Cache:** Suhbat qanchalik uzun bo'lsa (masalan, $4\,000$ token vs $100\,000$ token), oldingi matnni eslab turish uchun KV Cache shuncha ko'p VRAM yeydi.
- *Misolda:* $8\text{B}$ modelni FP16 da ($16 \text{ GB}$ vazn) bemalol ishlatish uchun odatda $16 \text{ GB}$ VRAM yetmaydi, kamida **$20\text{–}24 \text{ GB}$** VRAM tavsiya etiladi.

#### 2. Training (to'liq o'qitish) paytida — xotira talabi bir necha barobar sakraydi!
To'liq o'qitish (*Full Fine-Tuning* yoki noldan o'qitish) paytida xotirada bir vaqtning o'zida quyidagilar saqlanadi:
1. **Model vaznlari** (masalan, $2 \text{ bayt/parametr}$).
2. **Gradiyentlar** (har bir parametr uchun bitta gradiyent: yana $2\text{–}4 \text{ bayt/parametr}$).
3. **Optimizator holatlari (Optimizer States):** Mashhur *Adam / AdamW* optimizatori har bir parametr uchun FP32 formatda asosiy nusxa ($4 \text{ bayt}$), 1-moment ($4 \text{ bayt}$) va 2-moment ($4 \text{ bayt}$) saqlaydi — jami **$12 \text{ bayt/parametr}$**!
4. **Aktivatsiyalar (Activations):** Batch hajmi (*batch size*) va matn uzunligi qancha katta bo'lsa, aktivatsiyalar shuncha katta VRAM yeydi.

Keling, bitta $1\text{B}$ modelni standart aralash aniqlikda (Mixed Precision + AdamW) to'liq o'qitish uchun faqat vazn + gradiyent + optimizatorga qancha xotira ketishini hisoblaylik:
- Vaznlar (FP16) + Gradiyentlar (FP16) + AdamW (FP32 nusxa + 2 ta moment) $\approx 2 + 2 + 12 = 16 \text{ bayt/parametr}$!
- Demak, atigi **$1\text{B}$** modelni to'liq o'qitish uchun vaznning o'zi $2 \text{ GB}$ bo'lsa ham, o'qitish paytida **$16 \text{ GB}$ + aktivatsiyalar** (jami **$20\text{–}24 \text{ GB}$**) VRAM kerak bo'lib qoladi!

*(Shu sababli bugungi kunda AI muhandislari kam VRAM bilan katta modellarni o'qitish uchun **LoRA / QLoRA** kabi xotira tejovchi usullardan foydalanishadi).*

---

## 6. Aniqlik formatlari (Precision Formats)

Kompyuter hamma sonlarni $0$ va $1$ (bitlar) orqali saqlaydi. Lekin $3.1415926535$ kabi kasr sonni saqlash uchun unga nechta bit ajratamiz? $32$ ta bitmi? $16$ ta bitmi? Yoki shunchaki butun songa yaxlitlab $8$ ta bitmi?

Aynan mana shu tanlov **aniqlik formati (Precision Format)** deb ataladi.

Avval suzuvchi nuqtali son (**Floating Point — FP**) qanday tuzilganini juda sodda tushunib olaylik. U maktabda o'tgan ilmiy yozuvimizga o'xshaydi:
$$\pm \text{Mantissa} \times 2^{\text{Eksponenta}}$$
Bu yerda 3 ta qism bor:
- **Ishora (Sign — $1$ bit):** Son musbatmi (`+`) yoki manfiymi (`-`).
- **Eksponenta (Exponent):** Sonning **ko'lamini (diapazonini / range)** belgilaydi — son qanchalik ulkan ($10^{38}$) yoki qanchalik mitti ($10^{-38}$) bo'la olishi.
- **Mantissa (Fraction / Precision):** Sonning **aniqligini** — verguldan keyin nechta aniq raqam saqlay olishini belgilaydi.

Endi AI dunyosidagi 4 ta eng mashhur format bilan tanishamiz:

### 1. FP32 (Single Precision — 32-bit Floating Point)
- **Hajmi:** $32 \text{ bit} = 4 \text{ bayt}$.
- **Tuzilishi:** $1$ bit ishora + $8$ bit eksponenta + $23$ bit mantissa.
- **Xususiyati:** Juda yuqori aniqlik va juda keng diapazon ($\approx 10^{-38}$ dan $10^{38}$ gacha).
- **Qachon ishlatiladi:** Ilmiy hisoblashlar, yuqori raqamli barqarorlik zarur bo'lgan klassik chuqur o'qitish va optimizatorning asosiy vazn nusxalarini saqlashda.
- **Kamchiligi:** Ko'p VRAM egallaydi va zamonaviy GPU'larda 16-bitli formatlarga qaraganda sekinroq ishlaydi.

### 2. FP16 (Half Precision — 16-bit Floating Point)
- **Hajmi:** $16 \text{ bit} = 2 \text{ bayt}$ (FP32 dan **$2\times$ kam xotira**!).
- **Tuzilishi:** $1$ bit ishora + **$5$ bit eksponenta** + $10$ bit mantissa.
- **Afzalligi:** Xotira sarfini ikki barobar kamaytiradi, xotiradan o'qish tezligini oshiradi va Tensor Core'ga ega GPU'larda hisoblash tezligini (throughput) sezilarli darajada ($2\times\text{–}8\times$) oshiradi.
- **Kamchiligi:** Eksponentasi atigi $5$ bit bo'lgani uchun uning maksimal soni bor-yo'g'i **$65\,504$**! O'qitish paytida sonlar $65\,504$ dan oshib ketsa (**Overflow $\rightarrow$ `NaN`/`Inf`**) yoki juda kichrayib nolga aylanib qolsa (**Underflow**), o'qitish buzilib ketishi mumkin. Shuning uchun FP16 da o'qitganda maxsus *Loss Scaling* texnikasi ishlatiladi.

### 3. BF16 (Brain Floating Point 16 — 16-bit)
Google Brain jamoasi tomonidan maxsus sun'iy intellekt uchun ixtiro qilingan dahona format!
- **Hajmi:** $16 \text{ bit} = 2 \text{ bayt}$ (xuddi FP16 kabi xotirani $2\times$ tejaydi).
- **Tuzilishi:** $1$ bit ishora + **$8$ bit eksponenta** + $7$ bit mantissa.
- **Siri nimada?** Olimlar AI neyron tarmoqlari verguldan keyingi mayda aniqlikka (mantissa) unchalik injiq emasligini, lekin sonlarning ko'lami (eksponenta) keng bo'lishiga o'ta muhtojligini aniqlashdi. BF16 da eksponenta xuddi **FP32 dagidek $8$ bit**! Ya'ni u $10^{-38}$ dan $10^{38}$ gacha sonlarni bemalol sig'diradi va FP16 dagi *Overflow/Underflow* muammosidan deyarli xoli!
- **Qachon ishlatiladi:** Zamonaviy yirik AI modellarini (LLM'larni) o'qitishda **oltin standart** (NVIDIA Ampere/Hopper/Blackwell GPU'lari va Google TPU'larida to'liq qo'llab-quvvatlanadi).

### 4. INT8 / INT4 va undan past formatlar (Quantization — Kvantlash)
- **Hajmi:** INT8 = $8 \text{ bit} = 1 \text{ bayt}$ (FP32 dan $4\times$ kichik); INT4 = $4 \text{ bit} = 0.5 \text{ bayt}$ (FP32 dan $8\times$ kichik!).
- **Mohiyati:** Kasr (floating-point) sonlarni maxsus masshtablash orqali oddiy **butun sonlarga** (masalan, INT8 da $-128$ dan $+127$ gacha bo'lgan atigi $256$ ta qiymatga) o'girish. Bu jarayon **Quantization (Kvantlash)** deyiladi.
- **Hayotiy o'xshatish:** Sizning bo'yingiz $175.48392 \text{ sm}$ (FP32). Agar biz uni shunchaki $175 \text{ sm}$ (INT8) deb yozsak, biroz aniqlik yo'qoladi, lekin ko'pchilik vazifalar (masalan, kiyim o'lchamini tanlash) uchun bu mutlaqo yetarli va yozish/eslab qolish ancha yengil!
- **Qachon ishlatiladi:** Asosan tayyor modellarni ishlatish (**Inference**) paytida — VRAM hajmini keskin kamaytirish va javob berish tezligini oshirish uchun. (Shuningdek, eng yangi GPU'larda **FP8** va **FP4** formatlari ham kirib kelmoqda).

---

### Aniqlik formatlarini qiyosiy jadvalda ko'ring

| Format | Bit / Bayt | Diapazon (Range) | Aniqlik (Precision) | Asosiy qo'llanilishi |
| :--- | :--- | :--- | :--- | :--- |
| **FP32** | $32 \text{ bit}$ ($4 \text{ B}$) | Juda keng | Juda yuqori | Ilmiy hisob, barqaror o'qitish, asosiy vaznlar |
| **FP16** | $16 \text{ bit}$ ($2 \text{ B}$) | Tor (max $65\,504$) | O'rtacha-yuqori | Tezkor inference va *loss scaling* bilan o'qitish |
| **BF16** | $16 \text{ bit}$ ($2 \text{ B}$) | Juda keng (FP32 dek) | O'rtacha | **Zamonaviy AI/LLM o'qitish standarti** |
| **INT8 / INT4** | $8 / 4 \text{ bit}$ ($1 / 0.5 \text{ B}$) | Cheklangan butun son | Past (kvantlangan) | Tezkor va kam xotirali **Inference** |

### Muhim ogohlantirish: Pastroq aniqlik avtomatik ravishda "yaxshiroq" degani EMAS!
1. **Hardware qo'llab-quvvatlashi shart:** Agar eski GPU'da BF16 yoki INT8 uchun maxsus apparat tezlatgichi bo'lmasa, past aniqlik tezlikni oshirmasligi, hatto sekinlashtirishi mumkin.
2. **Sifat yo'qotish xavfi:** Agar model haddan tashqari qattiq kvantlansa (masalan, nozik tibbiy yoki matematik modelni noto'g'ri usulda 4-bitga tushirsangiz), uning aniqligi va javob sifati sezilarli darajada tushib ketishi mumkin. Har doim tezlik/xotira va sifat o'rtasida muvozanat topiladi.

![GPU VRAM hajmi, model o'lchami hisob-kitoblari va aniqlik formatlari (FP32, FP16, BF16, INT8, INT4)](../images/3-lesson/3-rasm%20gpu%20vram.jpg)

---

## 7. Training (O'qitish) vs Inference (Foydalanish / Xulosa chiqarish)

Sun'iy intellekt modelining hayoti ikki katta bosqichdan iborat: **Training** va **Inference**. Bu ikkisini farqlash nafaqat nazariya uchun, balki qanday GPU sotib olish yoki bulutdan ijaraga olishni hal qilishda ham hal qiluvchi ahamiyatga ega.

**Hayotiy o'xshatish:**
- **Training (O'qitish)** — bu talabaning universitetda $4$ yil davomida minglab kitob o'qib, mashqlar yechib, xato qilib, ustozidan tanbeh eshitib (loss), xatolarini tahlil qilib (backpropagation) va miyasidagi bilimlarini (weights) doimiy yangilab borish jarayonidir. Bu juda og'ir, uzoq va ko'p energiya talab qiladi.
- **Inference (Xulosa chiqarish)** — bu diplom olgan tayyor mutaxassisning ishga kirib, mijozlarning savollariga o'zining tayyor bilimi asosida tez va aniq javob berishidir. Endi u har safar kitob titkilab miyasini qaytadan o'qitmaydi — faqat mavjud bilimidan foydalanadi.

### Training (O'qitish) ichida nimalar sodir bo'ladi?
Training — bu ma'lumotlar yordamida model parametrlarini (vaznlarini) moslashtirish jarayonidir. Har bir o'qitish qadami (step) 4 bosqichdan iborat:
1. **Forward Pass (Oldinga o'tish):** Kirish ma'lumoti (masalan, rasm yoki matn) model qatlamlaridan o'tib, dastlabki bashorat chiqaradi. *Barcha oraliq aktivatsiyalar VRAM'da saqlab qolinadi!*
2. **Loss Calculation (Xatolikni hisoblash):** Modelning bashorati to'g'ri javob bilan solishtiriladi va qanchalik xato qilgani (Loss) hisoblanadi.
3. **Backpropagation (Xatolikni orqaga tarqatish):** Zanjir qoidasi (hosila olish) orqali xatolikda har bir parametrning "aybi" qancha ekanligi — **gradiyentlar** hisoblanadi. Bu hisob-kitob odatda Forward Pass'dan $2\times$ ko'p matematik amal talab qiladi!
4. **Weight Update (Vaznlarni yangilash):** Optimizator (masalan, AdamW) gradiyentlardan foydalanib, model vaznlarini biroz yaxshiroq tomonga o'zgartiradi.

Shuning uchun **Training**:
- Juda katta **hisoblash quvvati (FLOPs)** talab qiladi;
- Juda katta **VRAM** talab qiladi (vaznlar + aktivatsiyalar + gradiyentlar + optimizator holatlari);
- Odatda bir necha soat, kun yoki katta LLM'lar uchun haftalab/oylab to'xtovsiz davom etadi.

### Inference (Foydalanish) ichida nimalar sodir bo'ladi?
Inference — bu allaqachon o'qitilgan modeldan yangi ma'lumotlar uchun bashorat yoki javob olish jarayonidir.
- Faqat **1-bosqich — Forward Pass** bajariladi!
- Backpropagation yo'q! Gradiyentlar hisoblanmaydi! Optimizator holatlari kerak emas! Oraliq aktivatsiyalarni uzoq saqlab o'tirish shart emas!
- Natijada bitta so'rov uchun Inference Training'ga qaraganda ancha **yengilroq** va **kamroq VRAM** talab qiladi (ayniqsa INT8/INT4 kvantlash qo'llanilganda).

### Muhim nyuans: Inference har doim ham "arzon va yengil" bo'lavermaydi!
Bitta foydalanuvchi uchun bitta savolga javob berish yengil bo'lishi mumkin. Lekin tasavvur qiling, sizning AI xizmatingizdan bir vaqtning o'zida **millionlab foydalanuvchilar** foydalanmoqda (masalan, mashhur chat-botlar).
- Har bir foydalanuvchi javobni **zudlik bilan (past latency)** kutadi;
- Tizim soniyasiga minglab so'rovlarni (**yuqori throughput**) bajarishi kerak;
- Katta model (masalan, $100\text{B}+$ parametrli) doimiy ravishda VRAM'da yuklangan holda $24/7$ ishlashi shart.
Shuning uchun yirik AI kompaniyalarida real hayotda **Inference uchun sarflanadigan GPU resurslari va elektr energiyasi** ba'zan modelni bir marta o'qitish (Training) xarajatlaridan ham oshib ketadi!

### Training vs Inference qiyosiy jadvali

| Xususiyat | Training (O'qitish) | Inference (Foydalanish) |
| :--- | :--- | :--- |
| **Asosiy maqsad** | Model vaznlarini ma'lumotlar asosida o'rgatish | Tayyor model yordamida javob/bashorat olish |
| **Jarayonlar** | Forward + Loss + Backpropagation + Update | Faqat **Forward Pass** |
| **VRAM talabi** | **Juda yuqori** (Vazn + Gradiyent + Optimizator + Aktivatsiya) | **Pastroq** (Vazn + KV Cache + kichik buferlar) |
| **Aniqlik formati** | Odatda BF16 / FP16 / FP32 (Mixed Precision) | FP16 / BF16 / **INT8 / INT4** (Kvantlash keng qo'llaniladi) |
| **Asosiy ustuvorlik** | Maksimal **Throughput** (iloji boricha ko'p ma'lumotni tez o'qitish) | **Past Latency** (tezkor javob) va ko'p foydalanuvchiga xizmat ko'rsatish |

![AI modelini o'qitish (Training) va undan foydalanish (Inference) jarayonlarining taqqoslanishi](../images/3-lesson/4-rasm%20training%20vs%20inference.jpg)

---

## 8. Takrorlash va o'zini tekshirish (Quick Review)

3-darsdagi bilimlaringizni mustahkamlash uchun quyidagi 6 ta savolga avval matnga qaramasdan o'z so'zingiz bilan javob bering, so'ngra kalit javoblar bilan solishtiring.

### 1-savol: GPU nima qilish uchun loyihalashtirilgan?
- **O'ylab ko'rish uchun:** CPU'ning universal yondashuvidan GPU nimasi bilan farq qiladi?
- **Kalit javob:** GPU ko'p sonli o'xshash matematik operatsiyalarni **bir vaqtning o'zida parallel (baravar)** bajarish va yuqori o'tkazuvchanlik (*high throughput*) berish uchun loyihalashtirilgan. Dastlab grafika uchun yaratilgan, hozir esa AI, deep learning va ilmiy hisoblashlarda keng qo'llaniladi.

### 2-savol: Parallel hisoblash (Parallel Computing) nima?
- **O'ylab ko'rish uchun:** Ikki massivdagi $1\,000\,000$ ta sonni qo'shish misolini eslang.
- **Kalit javob:** Parallel hisoblash — bu bitta katta vazifani bir-biriga bog'liq bo'lmagan ko'plab kichik amallarga bo'lib, ularni ko'plab hisoblash birliklarida bir vaqtning o'zida (baravar) bajarish usulidir.

### 3-savol: Nima uchun GPU'lar chuqur o'qitish (Deep Learning) uchun juda foydali?
- **O'ylab ko'rish uchun:** Neyron tarmoqlar ichida qanday matematik amallar eng ko'p uchraydi?
- **Kalit javob:** Chunki chuqur o'qitish modellari asosan **matritsalarni ko'paytirish, vektor amallari, konvolyutsiyalar va attention** kabi ommaviy parallelizatsiya qilinadigan matematik operatsiyalarni milliardlab marta bajaradi. GPU minglab kichik hisoblash birliklari va tezkor xotirasi tufayli aynan shunday amallarni CPU'dan o'nlab/yuzlab marta tezroq bajaradi.

### 4-savol: VRAM nima uchun ishlatiladi?
- **O'ylab ko'rish uchun:** GPU hisob-kitob qilishi uchun uning o'z xotirasida qaysi 4–5 xil ma'lumot turishi kerak?
- **Kalit javob:** VRAM — bu GPU'ning o'z mahalliy o'ta tezkor xotirasi bo'lib, unda GPU hisob-kitob qilishi uchun zarur bo'lgan ma'lumotlar: **model vaznlari, kirish paketlari (batches), oraliq aktivatsiyalar, o'qitish paytidagi gradiyentlar va vaqtinchalik hisoblash buferlari** saqlanadi.

### 5-savol: Nima uchun AI modeli tizim RAM'iga sig'ishi, lekin GPU xotirasiga (VRAM) sig'masligi mumkin?
- **O'ylab ko'rish uchun:** RAM va VRAM alohida xotiralarmi va odatda qaysi birining hajmi kattaroq?
- **Kalit javob:** Chunki tizim RAM'i (CPU xotirasi) va VRAM (GPU xotirasi) ikki xil alohida fizik xotira bo'lib, ular avtomatik ravishda o'zaro almashtirilmaydi. Ko'pchilik kompyuterlarda RAM hajmi (masalan, $32 \text{ GB}$ yoki $64 \text{ GB}$) GPU'ning VRAM hajmidan (masalan, $8 \text{ GB}$ yoki $12 \text{ GB}$) ancha katta bo'ladi. Shuning uchun $16 \text{ GB}$ lik model RAM'ga bemalol sig'sa ham, $8 \text{ GB}$ VRAM'ga sig'maydi.

### 6-savol: Training va Inference o'rtasidagi farq nima?
- **O'ylab ko'rish uchun:** Qaysi birida *backpropagation* va *gradiyentlar* bor? Qaysi biri ko'proq VRAM talab qiladi?
- **Kalit javob:** **Training (o'qitish)** — ma'lumotlar asosida model vaznlarini moslashtirish jarayoni bo'lib, u *forward pass*, xatolikni hisoblash (*loss*) va *backpropagation* (gradiyentlarni hisoblash) bosqichlarini o'z ichiga oladi; shu sababli juda ko'p hisoblash va VRAM talab qiladi. **Inference (foydalanish)** — allaqachon o'qitilgan model yordamida bashorat yoki javob olish jarayoni (faqat *forward pass*); u bitta so'rov uchun yengilroq bo'lsa-da, katta modellarni ko'p foydalanuvchilarga xizmat qildirish hali ham katta GPU resurslarini talab qilishi mumkin.

---

## 9. Amaliy kichik mashq (3-darsni mustahkamlash)

### Mashq A: O'z kompyuteringizdagi GPU va VRAM ni tekshiring
1. **Windows'da:** `Ctrl + Shift + Esc` (Task Manager) $\rightarrow$ **Performance** $\rightarrow$ **GPU** bo'limiga kiring.
   - GPU modeli nomini (masalan, *Intel Iris Xe*, *AMD Radeon*, *NVIDIA GeForce RTX 3060*) va **Dedicated GPU memory** (bu aynan VRAM!) hajmini ko'ring.
2. **Agar NVIDIA GPU bo'lsa (Windows/Linux terminalida):**
   ```bash
   nvidia-smi
   ```
   Bu buyruq GPU modeli, jami VRAM, hozir band bo'lgan VRAM, harorat va GPU yuklamasini ($\%$) ko'rsatadi.
3. **Python / PyTorch orqali tekshirish:**
   ```python
   import torch

   if torch.cuda.is_available():
       props = torch.cuda.get_device_properties(0)
       print("GPU nomi:", props.name)
       print(f"Jami VRAM: {props.total_memory / (1024**3):.2f} GB")
   else:
       print("CUDA GPU topilmadi (hozircha CPU rejimida ishlayapsiz).")
   ```

### Mashq B: Aqliy hisob-kitob (AI muhandisi sinovi!)
Tasavvur qiling, sizda **$16 \text{ GB}$ VRAM** ga ega GPU bor. Sizga **$14\text{B}$ ($14 \text{ milliard}$)** parametrli yangi til modelini ishga tushirish (Inference) vazifasi berildi.
1. Bu modelning vaznlari **FP16** ($2 \text{ bayt}$) formatda qancha VRAM egallaydi? Sizning $16 \text{ GB}$ GPU'ingizga sig'adimi?
2. Agar uni **INT4** ($0.5 \text{ bayt}$) formatga kvantlasangiz, vaznlar qancha joy egallaydi? Endi sig'adimi?

*(Javobni tekshirish: 1) $14 \times 2 = 28 \text{ GB}$ — sig'maydi! 2) $14 \times 0.5 = 7 \text{ GB}$ — ha, bemalol sig'adi va yana $9 \text{ GB}$ joy KV Cache hamda oraliq buferlar uchun qoladi!)*