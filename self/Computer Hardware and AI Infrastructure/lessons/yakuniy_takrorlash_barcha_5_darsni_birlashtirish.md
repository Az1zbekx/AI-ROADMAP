# Yakuniy Takrorlash — Barcha 5 Darsni Birlashtirish (Final Review)

**Maqsad:** 1-darsdan 5-darsgacha o'rgangan barcha qismlarimizni — **CPU, RAM, SSD/HDD, GPU, VRAM, CUDA, GPU klasterlari va AI Data Markazlarini** — bitta yaxlit manzaraga birlashtirish, muammoga qarab to'g'ri apparat yoki texnologiyani tanlash ko'nikmasini shakllantirish, 10 ta yakuniy savol orqali bilimlarni sinovdan o'tkazish hamda nazariyani o'z kompyuteringizda 3 ta amaliy laboratoriya ishi yordamida mustahkamlash.

---

## Kirish: Bo'laklardan Yaxlit Tizimga!

Tabriklayman! Siz 5 ta katta darsni bosqichma-bosqich bosib o'tdingiz. Bu yo'lda biz eng kichik darajadan — bitta protsessor ichidagi mikroskopik registr va L1 keshdan boshlab, futbol maydonidek ulkan, megavattlab elektr iste'mol qiladigan AI data markazlarigacha ko'tarildik.

Endi eng muhim qadam qoldi: **nuqtalarni birlashtirish (Connecting the Dots)**.

Ko'pchilik talabalar har bir darsni alohida-alohida tushunadi: *"RAM nimaligini bilaman, VRAM nimaligini bilaman, CUDA nimaligini bilaman"*. Lekin haqiqiy AI/ML muhandisining kuchi alohida ta'riflarni yodlashda emas, balki **butun tizimni bitta tirik organizm sifatida ko'ra olishda**dir!

Agar ertaga sizning AI modelingiz sekin ishlasa, siz butun zanjirga qarab:
- *"Bu yerda diskdan o'qish sekinmi?"*
- *"Yoki CPU ma'lumot tayyorlab ulgurmayaptimi?"*
- *"Yoki RAM'dan VRAM'ga PCIe orqali ko'chirish tiqilib qoldimi?"*
- *"Yoki VRAM to'lib qoldimi?"*
- *"Yoki ko'p GPU'lar tarmoqda bir-birini kutib qolyaptimi?"*

deb aniq tashxis qo'ya olishingiz kerak. Keling, barcha 5 darsni yagona manzarada birlashtiramiz!

---

## 1. Kompyuterdan Data Markazigacha bo'lgan to'liq manzara

Quyidagi vertikal diagramma — siz o'rgangan butun kursning **yagona xaritasi**dir. Uni daftaringizga chizib oling va har bir o'q ($\downarrow$) nimani anglatishini his qiling:

```text
DASTURIY TA'MINOT (SOFTWARE)
Operatsion tizim (OS), Python, PyTorch, Ilovalar
                     |
                     v
KOMPYUTER APPARATI (COMPUTER HARDWARE)
CPU <----> RAM <----> SSD / HDD
 |
 | vazifa va ma'lumotlarni yuboradi (PCIe orqali)
 v
GPU <----> VRAM
 |
 | CUDA va GPU kutubxonalari (cuBLAS, cuDNN, NCCL, TensorRT)
 v
AI HISOB-KITOBI (AI COMPUTATION)
O'qitish (Training) / Foydalanish (Inference)
 |
 | bir nechta GPU va serverlar (NVLink / InfiniBand / Ethernet)
 v
GPU KLASTERI (GPU CLUSTER)
Tugunlar (Nodes) + Tezkor Tarmoq + Umumiy Xotira (Shared Storage)
 |
 v
AI DATA MARKAZI (AI DATA CENTER)
Hisoblash + Saqlash + Tarmoq + Elektr Quvvati + Sovutish
```

Keling, ushbu 7 qavatli zanjirning har bir qavatidan **bitta jonli sayohat** qilib o'tamiz.

### 1-qavat: Dasturiy ta'minot (Software) — "Boshqaruv pulti"
Hamma narsa siz yozgan g'oya va koddan boshlanadi:
- **Operatsion tizim (Linux / Windows / macOS)** kompyuterning barcha fizik qismlarini tartibga soladi.
- **Python** va **AI freymvorklari (PyTorch, TensorFlow, JAX)** sizga murakkab neyron tarmoqlarni oson va tushunarli tilda yozish imkonini beradi.
- Lekin esda tuting: dasturiy ta'minotning o'zi hech narsani hisoblay olmaydi — u buyruqlarni pastdagi apparat qavatiga uzatadi.

### 2-qavat: Kompyuter apparati (CPU $\leftrightarrow$ RAM $\leftrightarrow$ SSD/HDD) — "Bosh shtab"
- Doimiy fayllaringiz (kodlar, rasmlar, matnli datasetlar) elektrsiz ham o'chmaydigan **SSD / HDD** da saqlanadi.
- Dastur ishga tushganda operatsion tizim ularni tezkor, lekin elektrga bog'liq (*volatile*) ishchi stolga — **RAM** ga yuklaydi.
- **CPU** (universal protsessor) o'zining o'ta tezkor **L1/L2/L3 keshlari** yordamida dastur mantiqini boshqaradi, ma'lumotlarni tozalaydi, paketlarga (*batches*) ajratadi va keyingi qavatga tayyorlab beradi.
- Bularning hammasini **Motherboard** birlashtiradi, **PSU** elektr beradi, **Cooling** esa issiqlikni haydaydi.

### 3-qavat: GPU $\leftrightarrow$ VRAM — "Ommaviy parallel hisoblash dvigateli"
- CPU og'ir matritsa ko'paytirish, konvolyutsiya va Attention amallarini o'zi bajarib o'tirmaydi. U tayyorlangan ma'lumotlarni **PCIe** orqali GPU'ning mahalliy o'ta tezkor xotirasiga — **VRAM** ga ko'chiradi.
- **GPU** (minglab yadrolar va *Tensor Core*'lar) VRAM'dagi ma'lumotlarni soniyasiga terabaytlab tezlikda o'qib, millionlab matematik amallarni **bir vaqtda parallel** bajaradi.

### 4-qavat: CUDA va GPU kutubxonalari — "Tarjimon va tezlashtiruvchi"
- Python kodingiz NVIDIA GPU'siga tushunarli bo'lishi uchun o'rtada **CUDA** platformasi turadi.
- CPU GPU'ga **CUDA kernellarini** ishga tushirish buyrug'ini beradi.
- Orqa fonda **cuBLAS** (matritsalar), **cuDNN** (neyron tarmoq qatlamlari), **NCCL** (ko'p GPU aloqasi) va **TensorRT** (inference optimizatsiyasi) kutubxonalari har bir vatt energiyadan maksimal tezlik chiqarib beradi.

### 5-qavat: AI hisob-kitobi (Training / Inference) — "Foydali natija"
Bu qavatda barcha apparat va dasturiy kuch haqiqiy AI vazifasiga aylanadi:
- **Training (O'qitish):** *Forward pass $\rightarrow$ Loss $\rightarrow$ Backpropagation $\rightarrow$ Vaznlarni yangilash*. Ko'p hisoblash va ulkan VRAM (vaznlar + gradiyentlar + optimizator + aktivatsiyalar) talab qiladi. Odatda **BF16/FP16** ishlatiladi.
- **Inference (Foydalanish):** Faqat *Forward pass*. Tayyor model foydalanuvchilarga javob beradi. Past kechikish (*Latency*), yuqori o'tkazuvchanlik (*Throughput*), **Batching** va **INT8/INT4 kvantlash** muhim.

### 6-qavat: GPU Klasteri (GPU Cluster) — "Jamoaviy super-kuch"
Bitta GPU yoki bitta server yetarli bo'lmaganda:
- Bitta server ichidagi GPU'lar **NVLink** orqali birlashadi.
- O'nlab va minglab serverlar (**Nodes**) **InfiniBand** yoki tezkor **AI Ethernet** orqali bitta **Klaster** ga ulanadi.
- **Shared Storage** barcha serverlarga bir vaqtda dataset o'qish va checkpoint yozish imkonini beradi.
- **Data, Pipeline va Tensor Parallelism** usullari bitta ulkan modelni yuzlab GPU'lar o'rtasida taqsimlaydi.

### 7-qavat: AI Data Markazi (AI Data Center) — "Sun'iy Intellekt Zavodi"
Minglab serverlar uzluksiz ishlashi uchun bino miqyosidagi sanoat infratuzilmasi kerak:
- **Elektr quvvati:** Podstansiya, UPS batareyalari, zaxira generatorlar va PDU'lar.
- **Sovutish:** Havoli va to'g'ridan-to'g'ri chipga suyuqlikli sovutish (*Liquid Cooling*).
- **Ishonchlilik:** Monitoring (GPU utilization, harorat, tarmoq), zaxiralash (*Redundancy*), nosozlikka chidamlilik (*Fault Tolerance*), *Checkpointing*, *Scheduling (Slurm)* va *Orchestration (Kubernetes)*.

---

## 2. Vazifa uchun to'g'ri komponentni tanlash (Choose the Right Component)

Haqiqiy muhandislik — bu to'g'ri vositani to'g'ri joyda ishlatishdir. Quyidagi jadvalda AI infratuzilmasidagi **10 ta asosiy ehtiyoj** va ularning har birini hal qiluvchi eng muhim apparat yoki texnologiya jamlangan.

| Ehtiyoj (Need) | Eng muhim apparat yoki texnologiya | Nima uchun aynan shu? (Qisqa tushuntirish) |
| :--- | :--- | :--- |
| **1. Dastur buyruqlarini bajarish** | **CPU** | Universal, mantiqqa boy (`if/else`), ketma-ket amallar va operatsion tizimni boshqarishda tengsiz. |
| **2. Faol ma'lumotlarni tezkor saqlash** | **RAM** | CPU to'g'ridan-to'g'ri va tez murojaat qiladigan ishchi xotira (dasturlar, ochiq datasetlar shu yerda). |
| **3. Fayllarni doimiy saqlash** | **SSD / HDD** | Elektr o'chganda ham ma'lumotni saqlab qoladi (*non-volatile*). Tezkor ish uchun NVMe SSD, arzon arxiv uchun HDD. |
| **4. Parallel sonli amallarni bajarish** | **GPU** | Minglab hisoblash birliklari va Tensor Core'lar yordamida matritsa, vektor va Attention amallarini baravar bajaradi. |
| **5. Ma'lumotni GPU'ga yaqin saqlash** | **VRAM** | GPU chipining o'z yonidagi o'ta tezkor ($1\,000\text{–}3\,350 \text{ GB/s}$) xotira — model vaznlari va paketlar shu yerda turadi. |
| **6. NVIDIA GPU'lar uchun dasturlash** | **CUDA** | NVIDIA GPU'larida grafikadan tashqari universal parallel hisoblashlar (AI/ML) yozish platformasi va modeli. |
| **7. Bir nechta GPU'ni muvofiqlashtirish** | **GPU aloqa kutubxonalari (NCCL) va taqsimlangan dasturlar (PyTorch DDP/FSDP)** | Ko'p GPU'lar o'rtasida gradiyentlarni yig'ish (*AllReduce*) va modelni bo'lishni avtomatik boshqaradi. |
| **8. Bir nechta serverlarni bog'lash** | **Yuqori tezlikli tarmoq (InfiniBand / AI Ethernet)** | Turli serverlardagi GPU'lar bir-birini kutib qolmasligi uchun $400\text{–}800 \text{ Gbps}$ tezlik va past latency beradi. |
| **9. Keng ko'lamli AI yuklamalarini bajarish** | **GPU klasterlari va AI Data Markazlari** | Bitta kompyuterga sig'maydigan gigant modellarni o'qitish va millionlab foydalanuvchilarga xizmat ko'rsatish uchun. |
| **10. Tizimlarni ishonchli saqlash** | **Quvvat zaxirasi (UPS/Gen), sovutish, monitoring va zaxiralash (Redundancy)** | Nosozliklarni oldindan aniqlash, qizib ketish va tok uzilishining oldini olish hamda uzluksiz ishlashni ta'minlash uchun. |

### Muhandisning "Tashxis qo'yish" qo'llanmasi (Amaliy qo'llash)
Agar loyihangizda quyidagi muammolar chiqsa, jadvalga qarab darhol qaysi komponentni tekshirishni bilasiz:
- *Dastur ochilishi va fayl o'qilishi juda sekin:* **SSD/HDD** (HDD o'rniga NVMe SSD kerak).
- *Katta CSV fayl ochilganda kompyuter qotib qoldi:* **RAM** yetishmayapti (*swapping* ketmoqda).
- *`CUDA out of memory` xatosi chiqdi:* **VRAM** yetishmayapti (batch size'ni kamaytirish, kvantlash yoki kattaroq VRAM'li GPU kerak).
- *GPU bor, lekin PyTorch uni ko'rmayapti:* **CUDA / Driver / PyTorch** sozlamasi noto'g'ri.
- *8 ta GPU'li serverda o'qitish 1 ta GPU'dan bor-yo'g'i 2 marta tez:* **Aloqa (PCIe/NVLink/NCCL)** yoki **CPU ma'lumot yuklash (DataLoader)** tor bo'g'izga aylangan.

---

## 3. Yakuniy o'zini-tekshirish sinovi (Final Self-Test)

Bu qism — sizning 5 ta darsdan olgan bilimingizning **haqiqiy imtihoni**!
**Qoida:** Avval har bir savolni o'qing, pastdagi javobga qaramasdan o'z so'zingiz bilan (yoki daftarga qisqacha yozib) javob bering. Shundan keyingina **"To'liq va namunaviy javob"** bilan solishtirib, qaysi muhim detallarni esdan chiqarganingizni tekshiring.

---

### 1-savol: Python dasturini ochib, ma'lumotlar to'plamini (dataset) yuklaganingizda kompyuterda nimalar sodir bo'lishini tushuntiring.

*Yo'naltiruvchi fikr: SSD/HDD $\rightarrow$ OS $\rightarrow$ RAM $\rightarrow$ CPU/Cache zanjirini va nima uchun RAM sarfi fayl hajmidan katta bo'lishini eslang (1 va 2-darslar).*

**To'liq va namunaviy javob:**
1. Siz Python dasturini ishga tushirganingizda, **Operatsion tizim (OS)** Python interpretatorini va sizning skriptingizni doimiy xotiradan (**SSD yoki HDD**) o'qib, tezkor ishchi xotiraga — **RAM** ga yuklaydi.
2. **CPU** RAM'dan dastur buyruqlarini olib (tez-tez kerak bo'ladiganlarini o'zining **L1/L2/L3 keshlariga** joylab) bajarishni boshlaydi.
3. Kod dataset faylini (masalan, CSV faylni) o'qish qatoriga yetganda, CPU disk kontrolleriga buyruq beradi va fayl SSD/HDD dan o'qilib RAM'ga ko'chiriladi.
4. Python va OS ma'lumotlarni dastur obyektlariga (masalan, Pandas DataFrame'ga) aylantirish uchun RAM'dan joy ajratadi. Obyektlarning qo'shimcha xizmat ma'lumotlari (*overhead*), sonlarning $64$-bitli formatga kengayishi va oraliq nusxalar tufayli dataset RAM'da diskdagi hajmidan ko'pincha **$2\text{–}4$ barobar ko'p** joy egallaydi.
5. CPU RAM'dagi ma'lumotlarni qayta ishlaydi (filtrlaydi, hisoblaydi) va agar kerak bo'lsa, natijani ekranga chiqaradi yoki yangi fayl sifatida SSD/HDD ga saqlaydi. (Agar RAM yetmasa, tizim *swapping* ga tushib keskin sekinlashadi yoki `MemoryError` beradi).

---

### 2-savol: Nima uchun kompyuterga HAM RAM, HAM SSD xotira kerak?

*Yo'naltiruvchi fikr: Volatile vs Non-volatile, tezlik va xotira iyerarxiyasi qonunini eslang (2-dars).*

**To'liq va namunaviy javob:**
Kompyuterga ikkalasi ham kerak, chunki ular **mutlaqo boshqa-boshqa vazifalarni** bajaradi va bitta xotira turi bir vaqtning o'zida ham eng tez, ham eng katta, ham elektrsiz saqlovchi, ham arzon bo'la olmaydi:
- **RAM** — juda tezkor ($30\text{–}100+ \text{ GB/s}$, nanosekundlik kechikish), shuning uchun CPU faol dasturlar va ma'lumotlar bilan kutib qolmasdan ishlay oladi. Lekin RAM **volatile (elektrga bog'liq)** — kompyuter o'chishi bilan ichidagi hamma narsa o'chib ketadi va har bir GB uchun qimmatroq.
- **SSD** — **non-volatile (doimiy)** xotira bo'lib, kompyuter o'chirilganda ham operatsion tizim, dasturlar va katta fayllarni yillar davomida saqlab qoladi hamda arzonroq (katta hajm beradi). Lekin u RAM'dan ancha sekinroq, shuning uchun CPU to'g'ridan-to'g'ri SSD'da tez ishlay olmaydi.
Xulosa: **SSD — katta doimiy ombor**, **RAM — tezkor ishchi stol**. Ikkalasi birgalikda muvozanatli tizim yaratadi.

---

### 3-savol: CPU va GPU farqini amaliy misol yordamida tushuntiring.

*Yo'naltiruvchi fikr: Kam sonli kuchli yadrolar vs minglab kichik yadrolar; ketma-ket mantiqiy ish vs ommaviy parallel matematika (3-dars).*

**To'liq va namunaviy javob:**
- **CPU** — kam sonli ($4\text{–}128$ ta), lekin juda kuchli va murakkab yadrolarga ega **universal protsessor**. U ketma-ket, ko'plab mantiqiy shartlarga (`if/else`) ega vazifalarni va butun tizimni boshqarishni a'lo bajaradi.
- **GPU** — minglab kichikroq hisoblash birliklariga ega **parallel protsessor**. U bir-biriga o'xshash millionlab mustaqil matematik amallarni bir vaqtning o'zida bajarishga ixtisoslashgan.

**Amaliy misol:** Tasavvur qiling, sizda $4096 \times 4096$ o'lchamli ikkita matritsani ko'paytirish (yoki rasmning $10$ millionta pikseliga bir xil AI filtrini qo'llash) vazifasi bor.
- **CPU** bu vazifani bir nechta kuchli yadrolari bilan kichik guruhlarga bo'lib ketma-ket bajaradi (xuddi $8$ ta poyga mashinasi $5\,000$ odamni bir necha yuz marta qatnab tashigandek).
- **GPU** esa minglab yadrolarini bir lahzada ishga solib, natijaviy matritsaning minglab katakchalarini (yoki minglab piksellarni) **baravar** hisoblab chiqadi (xuddi $100$ ta avtobus $5\,000$ odamni bitta qatnovda olib ketgandek).
Lekin operatsion tizimni ishga tushirish, fayllarni ochish va dastur mantiqini boshqarishni faqat **CPU** qiladi — shuning uchun ular bir-birini to'ldiradi.

---

### 4-savol: Agar chuqur o'qitish (Deep Learning) modeli GPU'da bor bo'lgan VRAM'dan ko'proq xotira talab qilsa, nima sodir bo'ladi?

*Yo'naltiruvchi fikr: OOM xatosi va uni hal qilishning amaliy usullarini eslang (3 va 4-darslar).*

**To'liq va namunaviy javob:**
Agar model vaznlari, kirish paketlari (*batches*), aktivatsiyalar va o'qitish paytidagi gradiyent/optimizator holatlarining umumiy hajmi GPU'ning mahalliy **VRAM** sig'imidan oshib ketsa:
1. Odatda dastur darhol to'xtaydi va **`CUDA Out of Memory (OOM)`** xatosini chiqaradi.
2. Agar dastur maxsus *CPU offloading* (yetmagan qismini tizim RAM'iga chiqarib turish) rejimida ishlasa, dastur to'xtamasligi mumkin, lekin ma'lumotlar sekin PCIe shina orqali RAM va VRAM o'rtasida tinimsiz ko'chirilgani uchun **ishlash tezligi keskin (ba'zan $10\text{–}50$ barobar) tushib ketadi**.

*Muhandis buni qanday hal qiladi?* Batch hajmini kamaytirish, pastroq aniqlik formatiga o'tish (**FP16/BF16**, inference'da **INT8/INT4 kvantlash**), *gradient checkpointing* yoki **LoRA/QLoRA** ishlatish, yoki **Model Parallelism** (Pipeline/Tensor Parallelism) yordamida modelni bir nechta GPU'ga bo'lish orqali.

---

### 5-savol: CUDA, CUDA Toolkit va CUDA cores tushunchalarini tushuntiring. Ular bir-biridan qanday farq qiladi?

*Yo'naltiruvchi fikr: Platforma vs dasturiy to'plam vs fizik yadro (4-dars).*

**To'liq va namunaviy javob:**
Bu uchta atama bir oilaga tegishli, lekin mutlaqo har xil narsalardir:
1. **CUDA (Compute Unified Device Architecture):** NVIDIA'ning parallel hisoblash **platformasi va dasturlash modeli**. U NVIDIA GPU'laridan grafikadan tashqari universal hisoblashlar (AI/ML) uchun foydalanish imkonini beruvchi umumiy arxitektura va qoidalardir.
2. **CUDA Toolkit:** Dasturchilar kompyuterga o'rnatadigan **dasturiy vositalar to'plami (Software)**. Uning ichida CUDA kompilyatori (`nvcc`), optimallashtirilgan kutubxonalar (**cuBLAS, cuDNN** va b.), profiler va xatolarni topish vositalari bo'ladi.
3. **CUDA Cores:** NVIDIA GPU chipining ichida jismonan joylashgan **fizik apparat (Hardware)** hisoblash yadrolari. Aynan shu minglab kichik yadrolar parallel matematik amallarni bajaradi.

---

### 6-savol: GPU serveri (GPU Server) va GPU klasteri (GPU Cluster) o'rtasidagi farq nima?

*Yo'naltiruvchi fikr: Bitta tugun (Single-Node) vs ko'p tugunlar tarmog'i (Multi-Node) (4 va 5-darslar).*

**To'liq va namunaviy javob:**
- **GPU Server (bitta tugun / Node):** Bu ichida bir yoki bir nechta (masalan, $4$ ta yoki $8$ ta) GPU, server CPU'lari, katta RAM va mahalliy NVMe SSD o'rnatilgan **bitta alohida fizik kompyuter**. Undagi GPU'lar ona plata ichida PCIe yoki NVLink orqali juda tez bog'lanadi.
- **GPU Klasteri (GPU Cluster):** Bu yuqori tezlikdagi tarmoq (**InfiniBand** yoki data-markaz **AI Ethernet**) orqali birlashtirilgan **ko'plab GPU serverlar (o'nlab, yuzlab yoki minglab tugunlar) majmuasi** bo'lib, ular umumiy saqlash tizimi va boshqaruv dasturlari bilan bitta ulkan superkompyuter kabi birgalikda ishlaydi.

---

### 7-savol: Data Parallelism (Ma'lumotlar parallelizmi) ni o'z so'zingiz bilan tushuntiring.

*Yo'naltiruvchi fikr: Model nusxalanadi, ma'lumot bo'linadi, gradiyentlar birlashtiriladi (4-dars).*

**To'liq va namunaviy javob:**
**Data Parallelism** — bu bitta GPU'ga sig'adigan AI modelini ko'p GPU'larda tezroq o'qitish usulidir. Bunda:
1. Har bir GPU'ga **modelning to'liq nusxasi** yuklanadi.
2. O'qitish ma'lumotlari paketi (batch) teng qismlarga bo'linib, har bir GPU'ga **har xil ma'lumot bo'lagi** beriladi.
3. Har bir GPU o'z ma'lumotlari ustida mustaqil hisob-kitob qilib, o'z **gradiyentlarini** topadi.
4. So'ngra barcha GPU'lar (odatda **NCCL** kutubxonasi yordamida *AllReduce* amali orqali) o'z gradiyentlarini almashib, ularning **o'rtacha qiymatini** hisoblaydi va hamma GPU'dagi model vaznlarini aynan bir xil tarzda yangilaydi.

---

### 8-savol: Nima uchun taqsimlangan AI yuklamalariga (Distributed AI Workloads) o'ta tezkor tarmoq kerak?

*Yo'naltiruvchi fikr: Sinxronizatsiya va GPU'larning bekor kutib qolishi (4 va 5-darslar).*

**To'liq va namunaviy javob:**
Taqsimlangan o'qitishda turli serverlardagi GPU'lar har bir qadamda (ba'zan esa har bir qatlam ichida!) gigabaytlab hajmdagi **gradiyentlar, parametrlar va oraliq aktivatsiyalarni** bir-biri bilan almashishi shart.
Zamonaviy GPU'lar hisob-kitobni millisekundlarda tugatadi. Agar serverlar o'rtasidagi tarmoq sekin yoki yuqori kechikishli bo'lsa, GPU'lar hisoblashdan ko'ra bir-biridan tarmoq orqali ma'lumot kelishini kutishga ko'proq vaqt sarflaydi (*communication overhead*). Natijada qimmatbaho GPU'larning bandligi (*GPU utilization*) tushib ketadi va klaster kutilgan tezlikni bera olmaydi. Shuning uchun AI klasterlarida $400\text{–}800 \text{ Gbps}$ li **InfiniBand** yoki **AI Ethernet (RDMA)** ishlatiladi.

---

### 9-savol: Nima uchun AI data markazlariga maxsus elektr quvvati va sovutish tizimlari kerak?

*Yo'naltiruvchi fikr: Doimiy $90\%\text{–}100\%$ GPU yuklamasi, stoyka quvvati ($40\text{–}120+ \text{ kW}$) va issiqlik qonuni (5-dars).*

**To'liq va namunaviy javob:**
AI yuklamalari minglab yuqori quvvatli GPU'larni (har biri $700\text{–}1\,200 \text{ W}$) haftalab va oylab uzluksiz $90\%\text{–}100\%$ yuklamada ishlatadi. Natijada bitta server stoykasining quvvati oddiy ofis serveridan $10$ barobar yuqori ($40\text{–}120+ \text{ kW}$) bo'lib, butun data markaz **o'nlab-yuzlab megavatt** elektr talab qiladi.
1. **Maxsus elektr ta'minoti:** Bunday ulkan quvvatni uzluksiz yetkazib berish va hatto yarim soniyalik uzilishning oldini olish uchun shaxsiy podstansiyalar, **UPS** batareyalari, **zaxira generatorlar** va sanoat **PDU** lari zarur.
2. **Maxsus sovutish:** Serverga kirgan deyarli barcha elektr energiyasi **issiqlikka** aylanadi. Oddiy konditsioner va havo oqimi bunday zich issiqlikni olib chiqishga jismonan ulgurmaydi; shuning uchun GPU'lar *thermal throttling* bo'lmasligi va kuyib ketmasligi uchun **Direct-to-Chip suyuqlikli sovutish** yoki **Immersion sovutish** tizimlari qo'llaniladi.

---

### 10-savol: AI modelining to'liq sayohatini tasvirlab bering: ma'lumotlarni saqlash, o'qitish, checkpointing va inference.

*Yo'naltiruvchi fikr: 5-darsdagi 8 bosqichli Training zanjiri + Inference xizmat ko'rsatish jarayoni (5-dars).*

**To'liq va namunaviy javob:**
1. **Ma'lumotlarni saqlash (Data Storage):** Ulkan tozalangan datasetlar data markazning **Object Storage** yoki tezkor **Shared Storage** tizimida saqlanadi.
2. **O'qitish (Training):**
   - Server **CPU** lari va **RAM** datasetdan ma'lumotlarni o'qib, paketlarga (*batches*) tayyorlaydi.
   - Paketlar **PCIe** orqali GPU'larning **VRAM** iga uzatiladi.
   - GPU'lar (CUDA, cuBLAS, cuDNN yordamida) *forward* va *backward* hisob-kitoblarni bajaradi, ko'p GPU'li klasterda esa **NVLink / InfiniBand** va **NCCL** orqali gradiyentlarni almashib vaznlarni yangilaydi.
3. **Checkpointing (Nazorat nuqtalarini saqlash):** O'qitish haftalab davom etgani va uskuna nosozliklari yuz berishi mumkinligi sababli, modelning vaznlari va optimizator holati muntazam ravishda doimiy saqlash tizimiga (**Shared/Object Storage**) **Checkpoint** sifatida yozib boriladi, shunda uzilish bo'lsa ish to'xtagan joyidan davom ettiriladi.
4. **Baholash va optimallashtirish:** O'qitilgan model sinov ma'lumotlarida tekshiriladi, so'ngra tezkor ishlashi uchun optimallashtiriladi (masalan, **TensorRT**, **INT8/INT4 kvantlash**).
5. **Inference (Foydalanuvchilarga xizmat ko'rsatish / Serving):** Tayyor model maxsus inference serverlariga (masalan, vLLM, Triton) joylashtiriladi. Foydalanuvchi API orqali so'rov yuboradi $\rightarrow$ so'rov navbatga (*Request Queue*) tushadi $\rightarrow$ CPU kirishni tayyorlaydi $\rightarrow$ GPU paketlangan (*Batching*) so'rovlar ustida *Forward Pass* bajaradi $\rightarrow$ tayyor javob past kechikish (*Latency*) bilan foydalanuvchiga qaytariladi.

---

## 4. Amaliy laboratoriya ishlari (Suggested Practical Activities)

Nazariya faqat amaliyot bilan birlashganda haqiqiy ko'nikmaga aylanadi! Quyidagi 3 ta amaliy mashg'ulotni **hozir o'z kompyuteringizda** (yoki Google Colab'da) bajarib, ko'rgan raqamlaringizni daftaringizga yozib qo'ying.

---

### A-mashg'ulot — Kompyuteringizni ichkaridan tekshirish (Inspect Your Computer)

#### Windows foydalanuvchilari uchun:
1. Klaviaturada **`Ctrl + Shift + Esc`** tugmalarini birga bosing — **Task Manager (Vazifalar menejeri)** ochiladi.
2. Chap menyudan **Performance (Unumdorlik)** bo'limini tanlang.
3. Quyidagi 4 ta bo'limga birma-bir kirib, ko'rsatkichlarni ko'ring va yozib oling:
   - **CPU:**
     - Yuqori o'ng burchakda: **CPU modeli** (masalan, *13th Gen Intel Core i7-13700H* yoki *AMD Ryzen 5 5600H*).
     - Pastda: **Cores** (fizik yadrolar soni) va **Logical processors** (mantiqiy protsessorlar / oqimlar soni).
     - **L1, L2, L3 Cache** hajmlari.
   - **Memory (RAM):**
     - Yuqori o'ng burchakda: **Jami RAM hajmi** (masalan, $16.0 \text{ GB}$).
     - Pastda: **Speed** (masalan, $3200 \text{ MT/s}$ yoki $4800 \text{ MT/s}$) va **Slots used** (masalan, `2 of 2` — Dual-Channel ishlayotganini tekshiring!).
   - **Disk 0 (va Disk 1):**
     - Yuqori o'ng burchakda: **Disk modeli** va pastda **Type** (**SSD** mi yoki **HDD** mi?).
   - **GPU 0 (va agar diskret video karta bo'lsa, GPU 1):**
     - Yuqori o'ng burchakda: **GPU modeli** (masalan, *Intel UHD Graphics* — bu CPU ichidagi o'rnatilgan grafika; agar *NVIDIA GeForce RTX ...* bo'lsa — bu alohida kuchli diskret GPU!).
     - Pastda: **Dedicated GPU memory** — bu aynan sizning **VRAM** hajmingiz! (*Shared GPU memory* bilan adashtirmang — *Shared* bu tizim RAM'idan olinadigan sekin xotira).

#### macOS foydalanuvchilari uchun:
- Yuqori chap burchakdagi **Apple ($\text{}$) belgisi $\rightarrow$ About This Mac $\rightarrow$ More Info** (yoki **System Information** ilovasi) orqali Chip (masalan, *Apple M2/M3* — ARM arxitekturasi), Memory (Unified Memory) va Storage'ni ko'ring. Jonli yuklama uchun **Activity Monitor** ilovasini oching.

#### Linux foydalanuvchilari uchun:
Terminalda quyidagi qisqa buyruqlarni kiriting:
- `lscpu` — CPU modeli, arxitekturasi, yadro va oqimlari.
- `free -h` — RAM va Swap hajmi.
- `lsblk -d -o name,rota,size,model` — Disklar (`ROTA=0` = SSD, `ROTA=1` = HDD).
- `nvidia-smi` — NVIDIA GPU modeli, VRAM, harorat va drayver versiyasi.

---

### B-mashg'ulot — Python yordamida kompyuter apparatini tekshirish (`psutil`)

Endi AI/ML dasturchisidek kompyuter resurslarini bevosita **Python kodi** ichidan o'qib olamiz!

#### 1-qadam: `psutil` kutubxonasini o'rnatish
Terminalda (yoki VS Code terminalida / Colab katagida `!pip install psutil` deb) quyidagi buyruqni bering:

```bash
pip install psutil
```

#### 2-qadam: Skriptni ishga tushirish
`inspect_hardware.py` faylini yarating va quyidagi kodni yozib ishga tushiring:

```python
import psutil

print("CPU cores:", psutil.cpu_count(logical=False))
print("Logical CPUs:", psutil.cpu_count(logical=True))
print("RAM (GB):", round(psutil.virtual_memory().total / (1024**3), 2))
print("RAM used (%):", psutil.virtual_memory().percent)
```

#### Kodning har bir qatori nima qiladi?
- `psutil.cpu_count(logical=False)`: Kompyuteringizdagi **haqiqiy fizik yadrolar** sonini qaytaradi (masalan, `8`).
- `psutil.cpu_count(logical=True)`: Operatsion tizim ko'radigan **mantiqiy protsessorlar / oqimlar (Threads)** sonini qaytaradi (SMT/Hyper-Threading bo'lsa, masalan, `16`).
- `psutil.virtual_memory().total / (1024**3)`: `total` jami RAM'ni **baytlarda** qaytaradi. Biz uni $1024^3$ ga ($1 \text{ GiB} = 1024 \times 1024 \times 1024 \text{ bayt}$) bo'lib, gigabaytga o'giramiz va `round(..., 2)` bilan verguldan keyin $2$ xonagacha yaxlitlaymiz.
- `psutil.virtual_memory().percent`: Ayni lahzada jami RAM'ning **necha foizi band** ekanligini ko'rsatadi.

#### Muhim texnik eslatma (`psutil` cheklovi):
`psutil` faqat operatsion tizim darajasidagi CPU soni, RAM, disk bo'sh joyi va tarmoq kabi umumiy ma'lumotlarni beradi. U kompyuterdagi **barcha apparat detallarini aniqlay olmaydi** — masalan, u sizning GPU modelingizni, VRAM hajmini, RAM'ingiz DDR4 yoki DDR5 ekanligini yoki SSD'ingiz NVMe ekanligini ko'rsatmaydi. GPU'ni tekshirish uchun C-mashg'ulotga o'tamiz!

---

### C-mashg'ulot — PyTorch'da GPU va CUDA mavjudligini tekshirish

Agar kompyuteringizda (yoki Google Colab'da) **PyTorch** o'rnatilgan bo'lsa, quyidagi kodni ishga tushiring:

```python
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU count:", torch.cuda.device_count())
```

#### Natijani qanday tushunish kerak?
- Agar `CUDA available: True` chiqsa — **tabriklaymiz!** Sizning PyTorch muhitingiz NVIDIA GPU'ni ko'ryapti va siz chuqur o'qitish kodlarini `.to("cuda")` orqali GPU'da tezlashtirib ishlata olasiz!
  - `torch.cuda.get_device_name(0)`: 0-raqamli (asosiy) GPU nomini chiqaradi (masalan, *Tesla T4* yoki *NVIDIA GeForce RTX 4060*).
  - `torch.cuda.device_count()`: Tizimda nechta CUDA GPU borligini chiqaradi (oddiy kompyuterda `1`, AI serverda `4` yoki `8`).

#### DIQQAT: Agar `CUDA available: False` chiqsa-chi? (Eng muhim sabablar!)
`torch.cuda.is_available()` ning `False` qaytarishi **har doim ham "kompyuterda GPU yo'q" degani EMAS!** Buning 5 ta asosiy sababi bo'lishi mumkin:

1. **Kompyuterda NVIDIA GPU yo'q:** Sizda faqat *Intel*, *AMD* yoki *Apple Silicon (M1/M2/M3/M4)* GPU bor. *(Eslatma: Apple Mac'larda CUDA o'rniga `torch.backends.mps.is_available()` tekshiriladi!).*
2. **PyTorch'ning faqat CPU versiyasi o'rnatilgan:** Agar `PyTorch version` yonida `+cpu` yozuvi tursa (masalan, `2.5.1+cpu`), demak siz PyTorch'ni CUDA qo'llab-quvvatlashisiz o'rnatgansiz. Uni [pytorch.org](https://pytorch.org) dan CUDA versiyasi bilan qayta o'rnatish kerak.
3. **NVIDIA drayveri o'rnatilmagan yoki juda eski:** Terminalda `nvidia-smi` ishlamasa, avval NVIDIA'ning rasmiy drayverini o'rnatish/yangilash zarur.
4. **Google Colab'da GPU yoqilmagan:** Colab standart holatda faqat CPU beradi. Menyudan **Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU** ni tanlab qayta urinib ko'ring!
5. **Eski GPU modeli:** Juda eski NVIDIA GPU'lar zamonaviy PyTorch/CUDA versiyalari tomonidan qo'llab-quvvatlanmasligi mumkin.

---

### Shaxsiy "Apparat Pasporti" jadvali (Daftaringiz uchun)
A, B va C mashg'ulotlarni bajarganingizdan so'ng o'z kompyuteringiz haqida quyidagi kichik pasportni to'ldirib qo'ying:

- **CPU modeli va arxitekturasi:** `_______________________`
- **Fizik yadrolar / Mantiqiy oqimlar:** `____ Cores / ____ Threads`
- **Jami RAM hajmi va turi:** `____ GB (DDR4 / DDR5 / Unified)`
- **Asosiy disk turi va hajmi:** `____ GB (NVMe SSD / SATA SSD / HDD)`
- **GPU modeli va VRAM hajmi:** `_______________________ (____ GB VRAM)`
- **PyTorch `cuda.is_available()` natijasi:** `True / False`

---

## 5. Kursning Asosiy Xulosasi (Key Message)

Agar ushbu 5 darslik qo'llanmadan faqat bitta sahifani bir umrga eslab qolish kerak bo'lsa, aynan mana shu 8 ta ustunni va 1 ta oltin qoidani yodda saqlang:

**Kompyuter — bu bir-biri bilan uyg'un hamkorlik qiluvchi qismlar tizimidir:**

1. **CPU** — universal dastur buyruqlarini bajaradi va butun tizimni muvofiqlashtiradi.
2. **RAM** — ayni damda ishlatilayotgan faol ma'lumotlarni CPU uchun tezkor saqlab turadi.
3. **SSD va HDD** — fayllar, dasturlar va datasetlarni uzoq muddatga (elektrsiz ham) saqlaydi.
4. **GPU** — chuqur o'qitish va AI uchun mos bo'lgan ommaviy parallel matematik hisob-kitoblarni tezlashtiradi.
5. **VRAM** — GPU'ning o'ziga zarur bo'lgan model vaznlari va ma'lumotlarni chipga eng yaqin, o'ta tezkor xotirada ushlab turadi.
6. **CUDA** — NVIDIA GPU'larida umumiy maqsadli parallel hisoblashlar (AI/ML) yuritish uchun dasturiy platforma va modelni taqdim etadi.
7. **GPU klasterlari** — bitta mashinaga sig'maydigan vazifalar uchun ko'plab GPU'li serverlarni tezkor tarmoq orqali birlashtiradi.
8. **AI Data Markazlari** — Sun'iy Intellektni global masshtabda o'qitish va millionlab foydalanuvchilarga yetkazish uchun zarur bo'lgan hisoblash, saqlash, tarmoq, elektr quvvati va sovutish infratuzilmasini ta'minlaydi.

### Eng muhim oltin qoida:
> **Ma'lumotlarning ushbu komponentlar o'rtasida qanday harakatlanishini (Data Movement — bandwidth, latency, bottlenecks) tushunish, har bir komponentning o'zini alohida tushunish kabi — hatto undan ham muhimroqdir!**

---

## Keyingi qadamlar: AI/ML infratuzilmasida rivojlanish yo'lingiz

Endi sizda kompyuter apparatidan tortib AI data markazlarigacha mustahkam poydevor bor. Bundan keyin chuqurroq o'rganish uchun ajoyib yo'nalishlar:
1. **Amaliy PyTorch va GPU profiling:** `torch.profiler` yordamida o'z modelingizda qaysi qadam sekin ishlayotganini o'lchash.
2. **Linux va Docker asoslari:** AI serverlarining $99\%$ qismi Linux'da va Docker konteynerlarida ishlaydi.
3. **Kvantlash va LLM Serving amaliyoti:** `Ollama`, `vLLM` yoki `bitsandbytes` orqali $7\text{B}$–$8\text{B}$ modellarni $4$-bit formatda ishga tushirib sinab ko'rish.
4. **Cloud GPU amaliyoti:** Google Colab, Kaggle yoki RunPod'da haqiqiy bulutli GPU serverni sozlab, kichik modelni *fine-tuning* qilish.

**5 darslik "Kompyuter Apparatidan AI Data Markazlarigacha" o'quv qo'llanmasini muvaffaqiyatli yakunlaganingiz bilan tabriklayman!**