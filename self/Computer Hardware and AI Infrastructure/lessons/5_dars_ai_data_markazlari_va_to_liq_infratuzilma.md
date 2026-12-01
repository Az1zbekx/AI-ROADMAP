# 5-dars — AI Data Markazlari va To'liq Infratuzilma

**Maqsad:** Oldingi to'rtta darsda o'rgangan barcha qismlarimiz (**CPU, RAM, SSD/HDD, GPU, VRAM, CUDA va GPU klasterlari**) qanday qilib ulkan **AI Data Markazi (AI Data Center)** ichida birlashishini, bunday markazlarning 5 ta asosiy ustunini (hisoblash, xotira, tarmoq, elektr quvvati, sovutish), katta AI modelini **o'qitish (Training)** va foydalanuvchilarga **xizmat ko'rsatish (Inference)** infratuzilmalari qanday ishlashini, **Cloud GPU vs Local GPU** tanlovini hamda tizim ishonchliligi va monitoring asoslarini chuqur va sodda tilda o'rganish.

---

## Kirish: Bitta mikrochipdan "Sun'iy Intellekt Zavodi"gacha!

Keling, 1-darsdan shu kungacha bosib o'tgan ajoyib yo'limizga bir nazar tashlaylik:
- **1-darsda** biz bitta kompyuterning "miyasi" — **CPU**, ona plata, quvvat bloki va sovutish qanday ishlashini o'rgandik.
- **2-darsda** ma'lumotlar qayerda yashashi (**RAM, SSD, HDD**), xotira iyerarxiyasi hamda **Bandwidth** va **Latency** farqini tushundik.
- **3-darsda** sun'iy intellektning haqiqiy dvigateli — **GPU**, uning tezkor **VRAM** xotirasi, parallel hisoblash va aniqlik formatlarini (**FP32, FP16, BF16, INT8**) ko'rib chiqdik.
- **4-darsda** GPU'ga buyruq berish tili (**CUDA**), kutubxonalar (**cuBLAS, cuDNN, NCCL, TensorRT**) va o'nlab-minglab GPU'larni birlashtiruvchi **GPU klasterlari** hamda taqsimlangan o'qitish usullarini o'zlashtirdik.

Endi esa oxirgi va eng yirik masshtabga chiqamiz!
Siz telefoningizda ChatGPT, Gemini yoki boshqa AI ilovasini ochib savol yozganingizda, bu javob sizning telefoningiz ichida emas, balki dunyoning biror burchagida joylashgan, futbol maydonidek (ba'zan esa o'nlab futbol maydonidek!) ulkan binoda — **AI Data Markazida** yaratiladi.

Bugungi kunda muhandislar zamonaviy AI data markazlarini oddiy "kompyuterlar xonasi" emas, balki **"AI Zavodi" (AI Factory)** deb atashadi. Chunki xuddi an'anaviy zavodga xomashyo va elektr kirib, tayyor mahsulot chiqqanidek, AI zavodiga ulkan ma'lumotlar (dataset) va megavattlab elektr energiyasi kiradi — natijada esa **intellekt (o'qitilgan modellar va foydalanuvchilar uchun millionlab token/javoblar)** ishlab chiqariladi!

Keling, bu ulkan "AI Zavodi" ning eshigini ochib, ichkarida nimalar borligini qadam-baqadam ko'rib chiqamiz.

---

## 1. Data markaz (Data Center) nima?

**Data markaz (Ma'lumotlar markazi)** — bu hisoblash tizimlari (serverlar), ma'lumot saqlash qurilmalari, yuqori tezlikdagi tarmoq uskunalari, uzluksiz elektr ta'minoti va sanoat darajasidagi sovutish tizimlarini o'zida jamlagan maxsus jihozlangan binodir.

"Bulut" (**The Cloud**) degan chiroyli so'zni eshitganingizda, ma'lumotlaringiz osmonda, bulutlar orasida uchib yuribdi deb o'ylamang! **"Bulut" — bu aslida boshqa bir kompaniyaga (Google, Amazon AWS, Microsoft Azure va b.) tegishli bo'lgan, yerda mustahkam qurilgan ulkan data markazlardagi haqiqiy fizik kompyuterlardir!**

### Data markazlar qanday xizmatlarni qo'llab-quvvatlaydi?
Bugungi zamonaviy raqamli dunyoning deyarli har bir qadami data markazlarga tayanadi:
- **Bulutli hisoblash (Cloud Computing):** Kompaniyalar o'z serverlarini sotib olmasdan, internet orqali virtual mashinalar va GPU'larni ijaraga olishi.
- **Veb-saytlar va mobil ilovalar:** Telegram, Instagram, bank ilovalari, onlayn do'konlar — hammasi data markazlardagi serverlarda ishlaydi.
- **Ma'lumotlar bazalari (Databases):** Bank tranzaksiyalari, foydalanuvchi hisoblari, tibbiy yozuvlar.
- **Video striming:** YouTube, Netflix va jonli efirlarni millionlab odamlarga bir vaqtda uzatish.
- **AI modellarini o'qitish (AI Model Training):** Gigant neyron tarmoqlarni haftalab va oylab minglab GPU'larda o'qitish.
- **AI modellaridan foydalanish (AI Model Inference):** Millionlab foydalanuvchilarning chat, tarjima, rasm va kod yaratish so'rovlariga real vaqtda javob qaytarish.

### AI Data markazi oddiy ofis server xonasidan (yoki an'anaviy data markazdan) nimasi bilan farq qiladi?

Ko'pchilik *"Oddiy ofisdagi server xonasiga bir nechta GPU qo'yib qo'ysak, u AI data markazi bo'lib qolmaydimi?"* deb o'ylaydi. **Mutlaqo yo'q!** Ular orasidagi farq oddiy avtomobil garaji bilan kosmodrom orasidagi farqqa o'xshaydi.

| Xususiyat | Oddiy ofis server xonasi / An'anaviy Data Markaz | Zamonaviy AI Data Markazi |
| :--- | :--- | :--- |
| **Asosiy hisoblovchi** | Asosan **CPU** serverlar | Minglab yuqori quvvatli **GPU** (va TPU/AI tezlatgichlar) |
| **Bitta stoyka (Rack) quvvati** | Odatda $5 \text{ kW}$ – $15 \text{ kW}$ | $40 \text{ kW}$ dan $120 \text{ kW}+$ gacha ($10\times$ **ko'p!**) |
| **Sovutish usuli** | Oddiy konditsioner / Havo bilan sovutish | Kuchli sanoat havoli sovutish + **Suyuqlikli sovutish (Liquid Cooling)** |
| **Tarmoq (Networking)** | Oddiy $1\text{–}25 \text{ Gbps}$ Ethernet (asosan foydalanuvchi bilan aloqa) | $400\text{–}800 \text{ Gbps}$ **InfiniBand / AI Ethernet** (GPU'lar o'zaro tinimsiz gaplashadi) |
| **Yuklama xarakteri** | O'zgaruvchan (kunduzi ko'p, tunda kam — o'rtacha $20\%\text{–}40\%$ bandlik) | Doimiy ekstremal yuklama (haftalab/oylab $90\%\text{–}100\%$ bandlik) |
| **Xotira (Storage)** | Odatiy ma'lumotlar bazasi va fayl serverlari | Petabaytlab ma'lumotni soniyasiga terabaytlab uzatuvchi parallel NVMe tizimlari |

![AI Data Markazi tuzilishi, bulut tushunchasi va an'anaviy server xonasidan farqlari](../images/5-lesson/1-rasm%20AI%20data%20centers.jpg)

---

## 2. AI Data markazining 5 ta asosiy qismi

Har qanday zamonaviy AI data markazi **5 ta ulkan muhandislik ustuni** ustida turadi. Agar ulardan bittasi zaif bo'lsa, qolgan to'rttasi ham to'liq kuch bilan ishlay olmaydi.

---

### 2.1. Hisoblash serverlari (Compute Servers)
Data markazga kirganingizda ko'zingizga birinchi tashlanadigan narsa — bu uzun qatorlar bo'lib terilgan, balandligi taxminan $2 \text{ metr}$ keladigan qora metall shkaflar. Bular **stoykalar (Racks)** deb ataladi. Har bir stoykaning ichida o'nlab yassi, tortmaga o'xshash kompyuterlar — **serverlar (Nodes)** ustma-ust joylashtirilgan.

**AI Hisoblash serveri (GPU Server) ichida nimalar bo'ladi?**
Oddiy uy kompyuterida $1$ ta CPU va $1$ ta GPU bo'lsa, bitta standart AI GPU serveri (masalan, $8$-GPU li server tuguni) quyidagicha tuziladi:
- **$8$ ta data-markaz GPU'si** (masalan, NVIDIA H100/H200/B200) — ular ichkarida NVLink/NVSwitch orqali bir-biriga bog'langan.
- **$2$ ta kuchli server CPU'si** (jami $128\text{–}256+$ yadro) — ma'lumotlarni tayyorlash va GPU'larni boshqarish uchun.
- **$1 \text{ TB}$ – $2 \text{ TB}$ tizim RAM'i** — ulkan ma'lumot paketlarini ushlab turish uchun.
- **Mahalliy NVMe SSD'lar** ($30\text{–}60 \text{ TB}$) — tezkor vaqtinchalik kesh uchun.
- **$8$ tagacha yuqori tezlikli tarmoq kartasi (NIC)** — qo'shni serverlar bilan bog'lanish uchun.
- **Bir nechta qudratli quvvat bloklari (PSU)** — odatda $3\,000 \text{ W}$ dan $6\text{–}8$ ta (jami $10\text{–}15 \text{ kW}$ quvvat va zaxira bilan!).

---

### 2.2. Saqlash tizimlari (Storage Systems)
AI ma'lumotlarisiz GPU'lar shunchaki bo'sh aylanib turgan dvigatelga o'xshaydi. Data markazda trillionlab matnlar, millionlab soatlik videolar, milliardlab rasmlar, modelning oraliq nusxalari (**checkpoints**), tizim jurnallari (**logs**) va dastur fayllari saqlanishi kerak.

2-darsdagi xotira iyerarxiyasi tamoyili data markazda ham ishlaydi! Shuning uchun AI data markazlari **3 xil saqlash qavatidan** foydalanadi:

1. **Mahalliy NVMe SSD'lar (Local NVMe SSDs):**
   - *Qayerda:* Bevosita har bir GPU serverining o'z ichida.
   - *Vazifasi:* Eng tezkor kirish uchun (masalan, joriy o'qitilayotgan dataset bo'lagini vaqtincha keshlash, tez o'qiladigan vaqtinchalik fayllar).
   - *Kamchiligi:* Faqat o'sha bitta serverga tegishli; server buzilsa, ichidagi mahalliy ma'lumotga boshqa serverlar kira olmaydi.

2. **Umumiy tarmoq xotirasi (Shared Storage / Parallel File Systems):**
   - *Qayerda:* Alohida tezkor saqlash serverlarida (masalan, *Lustre*, *GPFS/Spectrum Scale*, *WekaFS* yoki yuqori unumdorlikli *NFS*).
   - *Vazifasi:* Yuzlab GPU serverlari **bir vaqtning o'zida** aynan bitta umumiy papkadan katta tezlikda dataset o'qishi va model checkpoint'larini yozishi uchun!
   - *O'xshatish:* Butun zavod ishchilari bir vaqtda kirib foydalana oladigan ulkan, avtomatlashtirilgan markaziy ombor.

3. **Obyektli saqlash tizimi (Object Storage):**
   - *Qayerda:* Masalan, Amazon S3, Google Cloud Storage yoki lokal MinIO/Ceph tizimlari.
   - *Vazifasi:* **Petabaytlab** ($1 \text{ PB} = 1\,000 \text{ TB}$) hajmdagi xom (raw) datasetlar, eski model versiyalari, arxivlar va zaxira nusxalarini nisbatan arzon, ishonchli va cheksiz kengaytirish mumkin bo'lgan tarzda saqlash.
   - *Xususiyati:* Papkalar daraxti emas, balki har bir faylni unikal kalitga ega "obyekt" sifatida saqlaydi.

---

### 2.3. Tarmoq infratuzilmasi (Networking)
Tarmoq — bu AI data markazining **qon aylanish va asab tizimi**dir. U serverlarni bir-biriga, serverlarni saqlash tizimlariga va butun data markazni internet orqali millionlab foydalanuvchilarga bog'laydi.

Data markaz tarmog'ining asosiy qismlari:
- **Tarmoq kartalari (NICs / SmartNICs / DPUs):** Har bir serverda joylashgan, ma'lumotlarni tarmoqqa chiqaruvchi va qabul qiluvchi portlar.
- **Kommutatorlar va Marshrutizatorlar (Switches & Routers):** Minglab kabellar kelib tutashadigan va ma'lumot paketlarini qaysi serverdan qaysi serverga eng qisqa yo'l bilan yuborishni soniyaning milliondan bir ulushida hal qiluvchi aqlli "chorrahalar".
- **Ethernet yoki InfiniBand:** 4-darsda o'rganganimizdek, yirik AI klasterlarida GPU'lararo aloqa (bunga **East-West Traffic** — serverlararo ichki trafik deyiladi) uchun $400\text{–}800 \text{ Gbps}$ tezlikdagi **InfiniBand** yoki data-markaz **AI Ethernet (RoCE)** qo'llaniladi. Foydalanuvchilar bilan tashqi aloqa esa (**North-South Traffic**) yuqori tezlikli Ethernet va internet kanallari orqali ketadi.
- **Optik tolali liniyalar (Fiber-Optic Links):** Oddiy mis kabellar (copper) juda yuqori tezlikda faqat $1\text{–}3 \text{ metr}$ masofagacha yaxshi ishlaydi, undan uzoqda signal so'nib qoladi. Shuning uchun data markaz ichidagi uzoq stoykalarni bog'lashda elektr signali o'rniga **lazer nuri (yorug'lik)** yordamida ma'lumot uzatuvchi shisha tolalar — **optik tola (fiber-optic)** ishlatiladi!

---

### 2.4. Elektr quvvati infratuzilmasi (Power Infrastructure)
Bitta zamonaviy AI data markazi **o'nlab yoki yuzlab Megavatt ($\text{MW}$)** elektr quvvati iste'mol qiladi! Taqqoslash uchun: **$100 \text{ MW}$ quvvat — bu taxminan $80\,000$ – $100\,000$ ta xonadonli butun bir o'rtacha shaharning elektr iste'moliga teng!**

Shuning uchun data markazda chiroqning hatto **yarim soniyaga** o'chib qolishi ham halokatli bo'ladi (haftalab davom etayotgan milliard dollarlik o'qitish to'xtab qoladi, millionlab foydalanuvchilar xizmatdan uziladi). Buning oldini olish uchun **4 qavatli elektr himoya zanjiri** quriladi:

```text
[ Shahar elektr tarmog'i (Utility Power / Podstansiya) ]
                         |
                         v
[ Zaxira Generatorlar (Backup Generators) ] ---> (Tok uzoq o'chsa yonadi)
                         |
                         v
[ Uzluksiz Quvvat Manbai (UPS - Batareyalar) ] -> (Birinchi soniyalarda ushlab turadi)
                         |
                         v
[ Quvvat Taqsimlash Bloklari (PDUs) ] ----------> (Har bir stoyka va serverga uzatadi)
                         |
                         v
                 [ AI Serverlar ]
```

Har bir bo'g'inning vazifasi:
1. **Utility Power (Shahar / Sanoat elektr tarmog'i):** Asosiy elektr manbai. Katta AI data markazlarining o'zining shaxsiy yuqori kuchlanishli elektr podstansiyalari bo'ladi (ko'pincha 2 ta mustaqil elektr liniyasidan ulanadi).
2. **UPS (Uninterruptible Power Supply — Uzluksiz quvvat manbai):** Ulkan akkumulyator (batareya) xonalari. Shahar elektr tarmog'i kutilmaganda uzilgan lahzada, UPS **$0 \text{ millisekund}$** ichida serverlarga tok berishni o'z zimmasiga oladi, shunda serverlar tok o'chganini hatto sezmaydi ham!
3. **Backup Generators (Zaxira generatorlar):** UPS batareyalari odatda faqat $10\text{–}30 \text{ daqiqa}$ ga yetadi. Shu bir necha daqiqa ichida tashqarida turgan ulkan dizel (yoki tabiiy gazli) generatorlar avtomatik ravishda ishga tushadi va shahar toki qaytgunicha data markazni **soatlab yoki kunlab** elektr bilan ta'minlab turadi.
4. **PDUs (Power Distribution Units — Quvvat taqsimlash bloklari):** Har bir server stoykasi (rack) ichiga o'rnatilgan, har bir serverga kerakli kuchlanishni aniq taqsimlab beruvchi va elektr sarfini real vaqtda o'lchab turuvchi "aqlli sanoat uzaytirgichlari".

---

### 2.5. Sovutish infratuzilmasi (Cooling Infrastructure)
Fizika qonuniga ko'ra, serverga kirgan deyarli $100\%$ elektr energiyasi hisob-kitob jarayonida **issiqlikka** aylanadi. Demak, $50 \text{ MW}$ elektr yeyayotgan AI data markazi ichkarida **$50 \text{ MW}$ quvvatli ulkan isitgich (pechka)** kabi issiqlik chiqaradi!

Agar bu issiqlik zudlik bilan olib chiqib ketilmasa, soniyalar ichida GPU'lar $95^\circ\text{C}+$ ga chiqib *thermal throttling* bo'ladi, bir necha daqiqada esa serverlar avtomatik o'chib qoladi yoki ishdan chiqadi.

Data markazlarda **3 ta asosiy sovutish usuli** qo'llaniladi:

1. **Havo bilan sovutish (Air Cooling):**
   - Eng an'anaviy usul. Data markazda stoykalar **Sovuq yo'lak (Cold Aisle)** va **Issiq yo'lak (Hot Aisle)** qilib joylashtiriladi: serverlarning old tomoni sovuq yo'lakdan salqin havoni tortib oladi, ichidagi qizigan qismlardan o'tkazadi va orqa tomonidan issiq havoni issiq yo'lakka chiqarib yuboradi. Ulkan sanoat konditsionerlari (CRAC/CRAH) issiq havoni sovutib, yana qaytaradi.
   - *Cheklovi:* Bitta stoyka quvvati $30\text{–}40 \text{ kW}$ dan oshib ketganda, havo bilan sovutish jismonan ulgurmay qoladi (havo issiqlikni yomon tashiydi).

2. **To'g'ridan-to'g'ri chipga suyuqlikli sovutish (Direct-to-Chip Liquid Cooling):**
   - Zamonaviy AI data markazlarining (masalan, NVIDIA H200, B200, GB200 stoykalarining) **asosiy standarti**!
   - Har bir GPU va CPU chipining ustiga maxsus metall plastina (**Cold Plate**) qo'yiladi. Uning ichidan yopiq naychalar orqali sovuq suyuqlik (odatda maxsus tozalangan suv va glikol aralashmasi) oqib o'tib, issiqlikni to'g'ridan-to'g'ri chipdan yutib olib chiqib ketadi.
   - *Afzalligi:* Suv havoga qaraganda issiqlikni taxminan **$3\,000$ barobar** samaraliroq tashiydi! Natijada bitta stoykaga $100\text{–}120+ \text{ kW}$ li GPU'larni zich joylashtirish mumkin bo'ladi.

3. **Immersion sovutish (Immersion Cooling — Suyuqlikka botirish):**
   - Maxsus yuqori zichlikdagi tizimlarda qo'llaniladigan futuristik usul. Butun bir server (ona plata, CPU, GPU, RAM — hammasi) **elektr tokini o'tkazmaydigan (dielektrik)** maxsus shaffof moy/suyuqlik bilan to'ldirilgan katta vannaga butunlay botirib qo'yiladi!
   - Suyuqlik har bir mikrosxemaga bevosita tegib turgani uchun issiqlikni bir tekisda olib ketadi va ventilyatorlarga umuman hojat qolmaydi.

---

## 3. Nima uchun AI data markazlariga bunchalik ko'p elektr quvvati va sovutish kerak?

Keling, buni oddiy raqamlar bilan hisoblab ko'ramiz — shunda masshtabni darhol his qilasiz!

Oddiy veb-sayt serveri (masalan, blog yoki onlayn do'kon) kun davomida o'rtacha $20\%\text{–}30\%$ yuklamada ishlaydi va bitta server taxminan $300\text{–}500 \text{ W}$ elektr yeydi.

AI yuklamalarida esa vaziyat butunlay boshqacha:
- Bitta zamonaviy data-markaz AI GPU'si (masalan, H100 yoki B200) to'liq yuklamada **$700 \text{ W}$ dan $1\,200 \text{ W}$ gacha** elektr iste'mol qiladi!
- Bitta $8$-GPU'li server (CPU, RAM, tarmoq va ventilyatorlar bilan) taxminan **$10 \text{ kW}$ – $14 \text{ kW}$** quvvat tortadi.
- Endi tasavvur qiling, bir kompaniya katta AI modelini o'qitish uchun **$16\,000$ ta GPU** ($2\,000$ ta server) ishlatyapti va bu GPU'lar **2 oy davomida kechayu kunduz $95\%\text{–}100\%$ yuklamada** to'xtovsiz ishlayapti!
  - Faqat serverlarning o'zi: $2\,000 \times 10 \text{ kW} = 20\,000 \text{ kW} = \mathbf{20 \text{ MW}}$!
  - Bunga sovutish tizimi, tarmoq kommutatorlari va saqlash tizimlarini qo'shsangiz, jami quvvat **$\approx 25\text{–}30 \text{ MW}$** ga chiqadi!

### Ikki bog'liq majburiyat va PUE ko'rsatkichi
Bu holat data markaz me'morlari oldiga bir-biriga chambarchas bog'liq ikkita qattiq talab qo'yadi:
1. **Yetarli elektr quvvatini serverlargacha barqaror yetkazib berish.**
2. **Uskunalar ishlab chiqargan o'sha ulkan issiqlikni binodan tashqariga olib chiqib ketish.**

Data markazning energiya samaradorligi **PUE (Power Usage Effectiveness)** degan ko'rsatkich bilan o'lchanadi:
$$\text{PUE} = \frac{\text{Data markaz iste'mol qilayotgan JAMI elektr quvvati}}{\text{Faqat IT uskunalari (server, storage, tarmoq) iste'mol qilayotgan quvvat}}$$
- Ideal (nazariy) qiymat: $\text{PUE} = 1.0$ (hamma tok faqat hisoblashga ketgan, sovutishga $0$ ketgan).
- Eski data markazlarda: $\text{PUE} \approx 1.8\text{–}2.0$ (har $1 \text{ W}$ hisoblash uchun yana $1 \text{ W}$ sovutishga ketadi!).
- Eng ilg'or zamonaviy AI data markazlarida (suyuqlikli sovutish bilan): $\text{PUE} \approx 1.1\text{–}1.2$.

**Zamonaviy AI dunyosining eng katta cheklovi:**
Bugungi kunda gigant AI kompaniyalarining nechta GPU sotib olib ishlata olishini ko'pincha pul emas, balki aynan **elektr quvvati va sovutish sig'imi** cheklab qo'ymoqda! Agar binoning elektr liniyasi va sovutish tizimi faqat $20 \text{ MW}$ ga mo'ljallangan bo'lsa, sizda bo'sh xona va pul bo'lsa ham, unga ortiqcha server qo'ya olmaysiz.

![AI Data Markazining 5 ta asosiy muhandislik ustuni, elektr quvvati, sovutish va PUE ko'rsatkichi](../images/5-lesson/2-rasm%20AI%20data%20center%205%20charachters.jpg)

---

## 4. AI o'qitish infratuzilmasi (AI Training Infrastructure): Misol ish jarayoni

Tasavvur qiling, bir AI kompaniyasi ulkan Katta Til Modelini (LLM) o'qitishni boshladi. Bu jarayon faqat *"GPU'ni yoqish"* emas, balki **8 ta bosqichdan iborat murakkab konveyer**dir. Keling, har bir bosqichda qaysi infratuzilma ishlashini va qayerda muammo (bottleneck) chiqishi mumkinligini ko'rib chiqamiz:

```text
[1. Dataset Storage] ---> [2. Data Loading (CPU/RAM)] ---> [3. Data Transfer (PCIe)]
                                                                      |
                                                                      v
[6. Checkpointing] <--- [5. GPU Communication (NVLink/IB)] <--- [4. GPU Computation]
        |
        v
[7. Evaluation] --------> [8. Deployment (Inference'ga chiqarish)]
```

### 1-bosqich: Datasetni saqlash (Dataset Storage)
Trillionlab so'zlardan (terabaytlab va petabaytlab ma'lumotlardan) iborat tozalangan o'qitish ma'lumotlari markaziy **Object Storage** yoki tezkor **Shared Storage** tizimida saqlanadi.
- *Mumkin bo'lgan tor bo'g'iz:* Agar saqlash tizimining o'qish tezligi (read throughput) past bo'lsa, yuzlab serverlar bir vaqtda fayl so'raganda disk tizimi tiqilib qoladi.

### 2-bosqich: Ma'lumotlarni yuklash va tayyorlash (Data Loading)
Har bir serverdagi **CPU yadrolari** va ma'lumot tayyorlovchi dasturlar (PyTorch `DataLoader` workers) xotiradan matn/rasmlarni o'qib oladi, ularni aralashtiradi (shuffle), tokenlarga ajratadi, bir xil o'lchamga keltiradi va tizim **RAM** ida chiroyli paketlar (**batches**) holiga keltiradi.
- *Mumkin bo'lgan tor bo'g'iz:* CPU yadrolari yoki RAM yetishmasa, GPU'lar $100\%$ quvvatda ishlash o'rniga "och" qolib, ma'lumot kelishini kutib o'tiradi (*Data Starvation*).

### 3-bosqich: Ma'lumotlarni GPU xotirasiga uzatish (Data Transfer)
Tayyorlangan paketlar (batches) tizim **RAM** idan ona platadagi **PCIe** shina orqali GPU'ning mahalliy **VRAM** xotirasiga ko'chiriladi. (Professional kodlarda bu bosqich hisoblash bilan bir vaqtda — asinxron va *pinned memory* orqali bajariladi).

### 4-bosqich: GPU hisob-kitobi (GPU Computation)
Endi GPU'ning minglab yadrolari va **Tensor Core**'lari (CUDA, cuBLAS, cuDNN orqali) ishga tushadi:
- **Forward Pass:** Kirish ma'lumoti model qatlamlaridan o'tadi va xatolik (Loss) hisoblanadi.
- **Backward Pass (Backpropagation):** Gradiyentlar hisoblanadi.

### 5-bosqich: GPU'lararo aloqa (GPU Communication)
Taqsimlangan o'qitishda (Data, Tensor, Pipeline Parallelism) GPU'lar **NCCL** kutubxonasi yordamida **NVLink** (server ichida) va **InfiniBand / AI Ethernet** (serverlar o'rtasida) orqali gradiyentlar va oraliq aktivatsiyalarni o'zaro almashib, model vaznlarini sinxron yangilaydi.
- *Mumkin bo'lgan tor bo'g'iz:* Tarmoq sekin bo'lsa yoki bitta tarmoq kabeli nosoz ishlasa, butun klasterdagi minglab GPU'lar sekinlashib qoladi!

### 6-bosqich: Nazorat nuqtasini saqlash (Checkpointing)
Katta modelni o'qitish haftalab davom etadi. Bu davrda bitta GPU kuyib qolishi, server qayta yuklanishi yoki dastur xato berishi deyarli **muqarrar**.
Agar siz jarayonni saqlab bormasangiz, 3 haftalik million dollarlik mehnat bir soniyada yo'qqa chiqadi!
Shuning uchun har ma'lum qadamda (masalan, har 30 daqiqada yoki bir necha soatda) modelning barcha vaznlari va optimizator holati **VRAM $\rightarrow$ RAM $\rightarrow$ Shared/Object Storage** ga **Checkpoint** sifatida yozib qo'yiladi. Biror nosozlik yuz bersa, o'qitish noldan emas, aynan oxirgi saqlangan checkpoint'dan davom ettiriladi!
- *Qiziq fakt:* Gigant modelning bitta checkpoint fayli **bir necha Terabayt** bo'lishi mumkin! Uni saqlash vaqtida GPU'lar to'xtab qolmasligi uchun tezkor *asinxron checkpointing* texnologiyalari qo'llaniladi.

### 7-bosqich: Baholash (Evaluation)
O'qitish davomida va oxirida model o'zi ilgari ko'rmagan sinov ma'lumotlarida (**validation / evaluation datasets**) tekshirilib, uning sifati, aniqligi va xavfsizligi baholanadi.

### 8-bosqich: Joylashtirish (Deployment)
Model yetarlicha sifatga erishgach, u o'qitish klasteridan olinadi, optimallashtiriladi (masalan, kvantlash, TensorRT) va foydalanuvchilarga xizmat ko'rsatadigan **Inference infratuzilmasiga** o'tkaziladi.

**Asosiy muhandislik xulosasi:** *"Zanjir o'zining eng zaif halqasicha kuchli!"* Dunyodagi eng kuchli GPU klasteri ham, agar uning saqlash tizimi sekin, tarmog'i zaif, RAM'i kam yoki dasturiy ta'minoti yomon yozilgan bo'lsa, o'z kuchining yarmini ham ko'rsata olmaydi.

---

## 5. AI Inference infratuzilmasi (AI Inference Infrastructure)

Modelni o'qitish — bu ishning faqat birinchi yarmi. Endi bu modelni real dunyoga chiqarib, soniyasiga minglab foydalanuvchilarning savollariga tez, barqaror va arzon javob berishini ta'minlash kerak. Bu — **AI Inference (Xulosa chiqarish) infratuzilmasi**!

Keling, siz AI chat-botga *"O'zbekiston poytaxti qayer?"* deb yozib `Send` tugmasini bosganingizdan to ekranda javob paydo bo'lgunigacha o'tadigan soddalashtirilgan yo'lni ko'rib chiqamiz:

```text
   Foydalanuvchi so'rovi (User Request)
                    |
                    v
         Ilova / API (Application / API)
                    |
                    v
      So'rovlar navbati (Request Queue)
                    |
                    v
     Inference Server (masalan, vLLM / Triton)
                    |
                    v
   CPU kirishni tayyorlaydi (Tokenizatsiya)
                    |
                    v
    GPU modelni ishga tushiradi (Forward Pass)
                    |
                    v
  Javobni qayta ishlash (Detokenizatsiya / Filtr)
                    |
                    v
    Foydalanuvchi javobni qabul qiladi!
```

Katta xizmatlarda bitta emas, balki yuzlab GPU serverlar **Load Balancer (Yuklama taqsimlovchi)** ortida turadi va kelayotgan millionlab so'rovlarni bo'shroq turgan GPU'larga teng taqsimlab beradi.

### Inference infratuzilmasining 5 ta eng muhim tushunchasi

#### 1. Latency (Kechikish)
**Bitta so'rovni** boshidan oxirigacha bajarish (yoki birinchi javobni chiqarish) uchun ketadigan vaqt.
LLM'larda muhandislar ikkita maxsus kechikish ko'rsatkichini o'lchashadi:
- **TTFT (Time To First Token):** Foydalanuvchi savol yuborganidan so'ng ekranda **birinchi so'z** paydo bo'lgunicha ketgan vaqt (masalan, $200 \text{ ms}$). Agar TTFT $5 \text{ soniya}$ bo'lsa, foydalanuvchi *"sayt qotib qoldi"* deb chiqib ketadi!
- **TPOT (Time Per Output Token):** Har bir keyingi so'zning chiqish oralig'i (o'qish tezligidan tezroq bo'lishi kerak, masalan, soniyasiga $30\text{–}80$ token).

#### 2. Throughput (O'tkazuvchanlik / Unumdorlik)
Ma'lum bir vaqt birligi ichida (masalan, $1 \text{ soniya}$ da) tizim jami **nechta so'rovni (requests/sec)** yoki **nechta tokenni (tokens/sec)** qayta ishlay olishi.
- *Latency* — bitta mijozning qanchalik tez xizmat olishi.
- *Throughput* — restoraningiz 1 soat ichida jami nechta mijozga xizmat ko'rsata olishi (bu to'g'ridan-to'g'ri biznesning xarajatini — har $1$ million token necha sentga tushishini belgilaydi!).

#### 3. Batching (Paketlash — So'rovlarni birlashtirish)
Agar GPU har safar faqat **1 ta** foydalanuvchining so'rovini hisoblasa, GPU'ning minglab yadrolarining ko'p qismi bekor turadi (chunki model vaznlarini VRAM'dan o'qish vaqt oladi).
**Batching** — bu bir nechta (masalan, $16$ ta yoki $64$ ta) turli foydalanuvchilarning so'rovlarini bitta paketga birlashtirib, GPU'ga **bir vaqtning o'zida** berishdir!
- *Foydasi:* **Throughput** bir necha barobar oshadi va GPU'dan unumli foydalaniladi.
- *Muvozanat (Trade-off):* Agar batch juda katta qilinsa, so'rovlar navbatda kutib qolishi va har bir foydalanuvchi uchun **Latency** biroz ortishi mumkin. (Zamonaviy tizimlarda *Continuous Batching* usuli qo'llaniladi — bir foydalanuvchining javobi tugashi bilan uning o'rniga darhol yangi foydalanuvchi so'rovi qo'shiladi!).

#### 4. Quantization (Kvantlash)
3-darsda o'rganganimizdek, model vaznlarini FP16 ($16$-bit) dan **FP8, INT8 yoki INT4** ($8$-bit / $4$-bit) kabi kichikroq formatlarga o'tkazish.
Inference'da bu ikki tomonlama ulkan foyda beradi:
1. Model $2\times\text{–}4\times$ kamroq VRAM egallaydi (demak, arzonroq GPU'ga sig'adi yoki kattaroq batch qabul qila oladi).
2. VRAM'dan vaznlarni o'qish hajmi kamaygani uchun javob chiqarish tezligi sezilarli darajada oshadi!

#### 5. Serving (Xizmat ko'rsatishga chiqarish)
O'qitilgan model faylini shunchaki Python skriptida emas, balki barqaror, xavfsiz, ko'p foydalanuvchini ko'tara oladigan, API orqali murojaat qilinadigan sanoat xizmatiga aylantirish jarayoni.
Bugungi kunda buning uchun maxsus yuqori tezlikdagi **Inference Serving** vositalari ishlatiladi: **vLLM**, **TensorRT-LLM**, **SGLang**, **NVIDIA Triton Inference Server**, **Ollama** (lokal foydalanish uchun).

### Training infratuzilmasi vs Inference infratuzilmasi

| Jihat | Training infratuzilmasi | Inference infratuzilmasi |
| :--- | :--- | :--- |
| **Asosiy maqsad** | Maksimal **Throughput** (modelni tezroq o'qitib tugatish) | **Past Latency** + yuqori **Throughput** (arzon va tez javob) |
| **Klaster tuzilishi** | Minglab GPU'lar **bitta yagona vazifa** uchun qattiq bog'langan (InfiniBand shart) | Ko'plab mustaqil kichik GPU guruhlari (nusxalar) — har biri alohida so'rovlarga javob beradi |
| **Geografik joylashuv** | Elektr arzon bo'lgan istalgan uzoq hududda bo'lishi mumkin | Foydalanuvchilarga **yaqin** mintaqalarda (tarmoq kechikishini kamaytirish uchun) |
| **Nosozlik ta'siri** | Bitta GPU o'chsa, butun o'qitish to'xtab checkpoint'dan qaytishi mumkin | Bitta server o'chsa, Load Balancer so'rovlarni boshqa serverlarga yo'naltiradi (foydalanuvchi sezmaydi) |

![AI o'qitish (8 bosqichli konveyer) va Inference infratuzilmalari arxitekturasi](../images/5-lesson/3-rasm%20ai%20training%20and%20inference.jpg)

---

## 6. Cloud GPU vs Local GPU — Qaysi birini tanlash kerak?

Har bir AI talabasi, dasturchisi va startapi ertami-kechmi shu savolga duch keladi:
> *"O'zimga qimmatbaho kuchli GPU'li kompyuter (Local GPU) sotib olaymi, yoki internet orqali bulutdan (Cloud GPU — AWS, Google Cloud, Azure, RunPod, Lambda Labs, Colab) ijaraga olib ishlataymi?"*

Keling, ikkala variantni xolisona solishtiramiz:

| Xususiyat | Local GPU (O'z kompyuteringizdagi GPU) | Cloud GPU (Bulutdan ijaraga olingan GPU) |
| :--- | :--- | :--- |
| **Apparat egaligi** | Fizik jihatdan qo'lingizda, o'zingizniki | Provayder data markazidan ijaraga olinadi |
| **Boshqaruv va texnik xizmat** | Drayver, sovutish, elektr, ta'mirlash — hammasi **sizning zimmangizda** | Infratuzilmaning katta qismini **provayder** boshqaradi |
| **Xarajat modeli** | Bir martalik katta boshlang'ich xarajat (**CapEx** — masalan, $\$1\,500\text{–}\$4\,000+$) | Foydalangan vaqtingizga qarab soatbay/oylik to'lov (**OpEx** — masalan, $\$0.5\text{–}\$3/\text{soat}$) |
| **Kengaytirish (Scalability)** | O'zingizdagi mavjud temir bilan cheklangan | Kerak bo'lganda $1$ ta ham, $8$ ta H100 ham (mavjud bo'lsa) bir necha daqiqada olish mumkin |
| **Ma'lumot maxfiyligi** | Ma'lumotlar uyingiz/ofisingizdan tashqariga chiqmaydi | Provayder xavfsizligi va shartnomasiga bog'liq |
| **Eng mos holat** | O'rganish, kundalik eksperimentlar, kichik/o'rta yuklamalar, doimiy $24/7$ foydalanish | Moslashuvchan, vaqtinchalik yoki juda katta (ko'p GPU'li) yuklamalar |

### Muhim moliyaviy haqiqat: "Cloud GPU har doim ham arzonroq" degani EMAS!

Ko'pchilik *"Bulutda soatiga atigi $\$2$ ekan, bu juda arzon!"* deb o'ylaydi. Keling, oddiy matematika qilib ko'ramiz:
- Agar siz bitta GPU'ni oyiga atigi $20 \text{ soat}$ (haftasiga $5 \text{ soat}$ eksperiment uchun) ishlatsangiz: $20 \times \$2 = \$40/\text{oy}$. Bunday holda **Cloud GPU** ancha arzon va qulay!
- Lekin agar siz o'sha GPU'ni $24/7$ (oyiga $720 \text{ soat}$) to'xtovsiz ishlatsangiz: $720 \times \$2 = \mathbf{\$1\,440/\text{oy}}$ (yiliga **$\$17\,280$**!). Bu pulga bir necha oy ichida o'zingizga juda kuchli lokal GPU kompyuter sotib olishingiz mumkin edi!

**Bulutdagi "yashirin" xarajatlarni ham unutmang:**
Cloud GPU narxi faqat GPU'ning soatlik narxidan iborat emas. Yakuniy hisobga quyidagilar ham qo'shiladi:
1. **Saqlash (Storage) narxi:** GPU'ni o'chirib qo'ysangiz ham, diskda qolgan terabaytlab dataset va checkpoint'lar uchun har oy pul to'laysiz.
2. **Tarmoq (Network Egress) narxi:** Ko'plab yirik bulut provayderlarida ma'lumotni bulutga yuklash bepul, lekin undan katta ma'lumotni tashqariga yuklab olish (egress) pullik bo'ladi.
3. **Unutib qoldirilgan serverlar (Idle Instances):** Dasturchi juma kuni kechqurun $8$-GPU li bulutli serverni yoqiq qoldirib ketib, dushanba kuni kelganda minglab dollar hisob chiqib qolgani amaliyotda tez-tez uchraydigan achchiq holatdir!

**Talabalar uchun oltin maslahat:** O'rganish bosqichida oddiy noutbuk + bepul/arzon bulutli muhitlar (Google Colab, Kaggle) eng yaxshi boshlanishdir. Doimiy va ko'p eksperiment qila boshlaganingizda o'rta darajadagi lokal GPU (masalan, $12\text{–}24 \text{ GB}$ VRAM) o'zini tez oqlaydi; ulkan modellarni ($70\text{B}+$) o'qitish uchun esa har doim Cloud GPU klasteridan vaqtincha foydalanish eng oqilona yo'ldir.

![Cloud GPU va Local GPU taqqoslanishi, yashirin xarajatlar hamda monitoring asoslari](../images/5-lesson/4-rasm%20cloud%20gpu%20vs%20local.jpg)

---

## 7. Ishonchlilik va Monitoring (Reliability and Monitoring)

Bitta uy kompyuteringiz yilda 1 marta qotib qolsa yoki qayta yuklansa, bu unchalik katta fojia emas.
Endi tasavvur qiling: sizda **$10\,000$ ta GPU** va **$1\,250$ ta server** dan iborat AI data markazi bor!
Ehtimollar nazariyasiga ko'ra, agar bitta komponentning bir kunda buzilish ehtimoli juda kichik ($0.01\%$) bo'lsa ham, $10\,000$ ta komponent bor joyda **DEYARLI HAR KUNI** nimadir buziladi: biror NVMe disk ishdan chiqadi, bitta RAM moduli xato beradi, biror optik kabelda signal uziladi yoki GPU haddan tashqari qizib ketadi!

Shuning uchun data markazlarda muammolarni ular katta avariyaga aylanmasidan **oldin** aniqlash uchun doimiy **Monitoring** tizimi (masalan, *Prometheus, Grafana, NVIDIA DCGM*) ishlaydi.

### Eng muhim 8 ta monitoring ko'rsatkichi (Metrics)

| Ko'rsatkich (Metric) | Nimani ko'rsatadi? | Muammo belgisi (Red Flag) nima? |
| :--- | :--- | :--- |
| **1. GPU Utilization ($\%$)** | GPU hisoblash yadrolari vaqtning necha foizida band | Agar o'qitish paytida $10\%\text{–}30\%$ bo'lsa — demak GPU bekor o'tiribdi (CPU/disk/tarmoq tor bo'g'izi!). Yaxshi o'qitishda $85\%\text{–}99\%$ bo'lishi kerak. |
| **2. GPU Memory (VRAM) Usage** | VRAM'ning qancha qismi band ($\text{GB}$ / $\%$) | To'xtovsiz oshib borishi (**Memory Leak** belgisi) yoki $100\%$ ga yaqinlashishi (**OOM** xatosi xavfi). |
| **3. GPU Temperature & Power** | Harorat ($^\circ\text{C}$) va elektr quvvati ($\text{W}$) | Harorat $85^\circ\text{C}+$ ga chiqsa — sovutishda muammo, *thermal throttling* boshlanadi. |
| **4. CPU Utilization ($\%$)** | CPU yadrolarining bandligi | $100\%$ ga qadalib qolsa, CPU GPU'ga ma'lumot (batch) tayyorlab ulgurmayapti. |
| **5. RAM Usage** | Tizim tezkor xotirasining bandligi | $95\%+$ ga chiqsa, tizim **swapping** ga tushadi va butun server sekinlashadi. |
| **6. Disk Capacity & Read/Write Speed** | Diskda bo'sh joy va o'qish/yozish tezligi | Disk $100\%$ to'lsa (ko'pincha katta loglar yoki checkpoint'lar sababli), dastur darhol to'xtaydi! |
| **7. Network Throughput & Errors** | Tarmoq tezligi va yo'qolgan paketlar (packet drops) | Tarmoq xatolari ko'paysa, distributed training sinxronizatsiyasi keskin sekinlashadi. |
| **8. Server Health (ECC, Fans, PSU)** | Xotira xatolari, ventilyator tezligi, quvvat bloki holati | ECC xatolarining ko'payishi GPU yoki RAM yaqin kunlarda ishdan chiqishidan oldindan ogohlantiradi. |

![AI Training Monitor boshqaruv paneli: GPU, VRAM, harorat, CPU, RAM, disk va tarmoq ko'rsatkichlari](../images/5-lesson/5-rasm%20monitoring.jpg)

### Ishonchlilik va boshqaruvning 5 ta asosiy tushunchasi

1. **Redundancy (Zaxiralash / Dublikatsiya):**
   Har bir hayotiy muhim qismdan bitta emas, kamida **ikkita** (yoki $N+1$) qo'yish. Masalan: har bir serverda $2$ ta mustaqil quvvat bloki (biri kuysa, ikkinchisi ushlab qoladi), $2$ ta tarmoq yo'li, data markazda $2$ ta mustaqil elektr liniyasi.

2. **Fault Tolerance (Nosozlikka chidamlilik):**
   Tizimning biror qismi (masalan, bitta disk, bitta server yoki bitta tarmoq kommutatori) ishdan chiqqanda ham **butun xizmat to'xtab qolmasdan ishlashda davom eta olish** qobiliyatidir.

3. **Checkpointing (Nazorat nuqtalarini saqlash):**
   Uzoq davom etadigan AI o'qitish jarayonining holatini muntazam saqlab borish, shunda nosozlik yuz berganda ishni yo'qotmasdan to'xtagan joyidan davom ettirish mumkin bo'ladi.

4. **Scheduling (Rejalashtirish):**
   Katta tashkilotda $50$ ta AI muhandisi bitta $64$-GPU li klasterdan foydalanmoqchi. Kim qaysi GPU'ni qachon oladi? **Scheduler** (masalan, superkompyuterlar va AI tadqiqotlarida mashhur **Slurm**) navbatni boshqaradi va bo'shagan GPU resurslarini adolatli hamda samarali tarzda vazifalarga (jobs) taqsimlab beradi.

5. **Orchestration (Orkestrlash / Boshqarish):**
   Yuzlab serverlar bo'ylab minglab dastur konteynerlari va AI xizmatlarini avtomatik ishga tushirish, kuzatish, buzilgan konteynerni avtomatik qayta tiklash va yuklama oshganda yangi nusxalarini ko'paytirish (*autoscaling*). Bu sohada dunyodagi eng mashhur standart — **Kubernetes (K8s)** dir.

---

## 8. Muhim AI infratuzilma lug'ati (Vocabulary)

Ushbu 12 ta atama har bir AI/ML muhandisi, MLOps mutaxassisi va suhbat (interview) jarayonida eng ko'p uchraydigan asosiy lug'atdir. Ularni o'z so'zingiz bilan tushuntira olishingiz kerak:

| Atama (Term) | Sodda va aniq ma'nosi |
| :--- | :--- |
| **Server** | Boshqa kompyuterlar yoki foydalanuvchilarga hisoblash resurslari, ma'lumotlar yoki xizmatlar taqdim etuvchi maxsus kompyuter. |
| **Rack (Stoyka)** | Data markazda serverlar, tarmoq kommutatorlari va quvvat taqsimlagichlari ustma-ust o'rnatiladigan standart metall shkaf/karkas. |
| **Node (Tugun)** | Klaster tarkibidagi **bitta alohida kompyuter** (server). Masalan, "8-GPU li node". |
| **Cluster (Klaster)** | Bitta yagona kuchli tizim sifatida birgalikda ishlash uchun yuqori tezlikli tarmoq orqali birlashtirilgan ko'plab tugunlar (kompyuterlar) guruhi. |
| **GPU Utilization** | GPU hisoblash bloklarining ayni damda qanchalik band ekanligi ko'rsatkichi (foizda, $0\%\text{–}100\%$). |
| **VRAM Utilization** | GPU'ning mahalliy tezkor xotirasidan (VRAM) qancha qismi band qilinganligi (GB yoki foizda). |
| **Throughput** | Vaqt birligi ichida (masalan, $1 \text{ soniya}$ da) bajarilgan umumiy ish hajmi (masalan, soniyasiga nechta rasm, so'rov yoki token). |
| **Latency** | Bitta alohida so'rov yuborilganidan to unga javob olingunicha (yoki birinchi javob kela boshlagunicha) ketgan kutish vaqti. |
| **Checkpoint** | Modelning yoki o'qitish jarayonining ma'lum bir lahzada doimiy xotiraga saqlab qo'yilgan to'liq holati (vaznlar, optimizator, qadam raqami). |
| **Orchestration** | Ko'plab serverlar bo'ylab dasturlar, konteynerlar, yuklamalar va hisoblash resurslarini avtomatik tarzda muvofiqlashtirish va boshqarish (masalan, Kubernetes). |
| **Data Parallelism** | Har bir GPU'da modelning to'liq nusxasi bo'lib, har bir GPU o'qitish ma'lumotlarining har xil qismini parallel qayta ishlashi va gradiyentlarni birlashtirishi. |
| **Inference Serving** | O'qitib bo'lingan AI modelini real ilovalar va foydalanuvchilar API orqali tezkor, barqaror ishlata oladigan xizmat holatiga keltirish. |

---

## 9. Takrorlash va o'zini tekshirish (Quick Review)

5-darsdagi bilimlaringizni mustahkamlash uchun quyidagi 7 ta savolga avval matnga qaramasdan o'z so'zingiz bilan javob bering, so'ngra kalit javoblar bilan tekshiring.

### 1-savol: Data markaz (Data Center) nima?
- **O'ylab ko'rish uchun:** Uning ichida qaysi 5 ta asosiy infratuzilma jamlangan?
- **Kalit javob:** **Data markaz** — bu hisoblash serverlari, ma'lumot saqlash tizimlari, tarmoq uskunalari, elektr quvvati ta'minoti va sovutish tizimlarini o'zida jamlagan maxsus obyekt bo'lib, u bulutli xizmatlar, veb-ilovalar, ma'lumotlar bazalari, video striming hamda AI modellarini o'qitish va ishlatishni ta'minlaydi.

### 2-savol: AI data markazini oddiy ofis server xonasidan nima farqlab turadi?
- **O'ylab ko'rish uchun:** GPU zichligi, elektr quvvati, sovutish va tarmoq tezligini solishtiring.
- **Kalit javob:** AI data markazi oddiy server xonasidan ancha yuqori **GPU hisoblash zichligi**, har bir stoyka uchun o'n barobar ko'p **elektr quvvati** ($40\text{–}120+ \text{ kW}$), ilg'or **suyuqlikli sovutish**, GPU'lararo $400\text{–}800 \text{ Gbps}$ li **InfiniBand/AI Ethernet** tarmog'i, ulkan tezlikdagi parallel saqlash tizimlari va uzoq muddatli $90\%\text{–}100\%$ uzluksiz yuklamaga chidamliligi bilan tubdan farq qiladi.

### 3-savol: Nima uchun elektr quvvati va sovutish bunchalik muhim?
- **O'ylab ko'rish uchun:** Elektr energiyasi oxir-oqibat nimaga aylanadi va u data markaz hajmini qanday cheklaydi?
- **Kalit javob:** AI yuklamalari minglab GPU'larni uzoq muddat davomida maksimal yuklamada ishlatadi, bu esa ulkan elektr energiyasi talab qiladi. Serverga kirgan deyarli barcha elektr energiyasi issiqlikka aylangani sababli, bu issiqlikni samarali olib chiqib ketish shart (aks holda uskunalar sekinlashadi yoki ishdan chiqadi). Elektr quvvati va sovutish sig'imi data markaz nechta serverni ishlata olishini belgilovchi asosiy cheklovdir.

### 4-savol: Saqlangan datasetdan GPU hisob-kitobigacha bo'lgan yo'lni tasvirlab bering.
- **O'ylab ko'rish uchun:** Storage $\rightarrow$ CPU/RAM $\rightarrow$ PCIe $\rightarrow$ VRAM $\rightarrow$ GPU zanjirini eslang.
- **Kalit javob:** 1) Dataset **Storage** (Object/Shared Storage yoki mahalliy NVMe SSD) da saqlanadi; 2) **CPU** va ma'lumot yuklovchi ishchilar (workers) fayllarni o'qib, tozalab, paketlar (batches) holida tizim **RAM** iga tayyorlaydi; 3) Tayyor paketlar **PCIe** orqali **RAM** dan GPU'ning **VRAM** xotirasiga ko'chiriladi; 4) **GPU** o'z yadrolari va Tensor Core'lari yordamida VRAM'dagi ma'lumotlar ustida forward/backward hisob-kitoblarni bajaradi (kerak bo'lsa NVLink/tarmoq orqali boshqa GPU'lar bilan almashadi).

### 5-savol: Training (o'qitish) va Inference (foydalanish) infratuzilmalari o'rtasidagi farq nima?
- **O'ylab ko'rish uchun:** Asosiy maqsad (Throughput vs Latency), klaster bog'liqligi va joylashuvni solishtiring.
- **Kalit javob:** **Training infratuzilmasi** maksimal *throughput* ga qaratilgan bo'lib, minglab GPU'lar bitta katta modelni o'qitish uchun o'ta tezkor tarmoq (NVLink/InfiniBand) orqali qattiq bog'langan bo'ladi va doimiy checkpointing talab qiladi. **Inference infratuzilmasi** esa ko'plab foydalanuvchilarga **past kechikish (low latency)** bilan javob berishga, so'rovlarni navbatga qo'yib paketlashga (**batching**), kvantlashga (**quantization**) va foydalanuvchilarga yaqin joylashgan ko'plab mustaqil nusxalarda uzluksiz xizmat ko'rsatishga (**serving**) mo'ljallangan.

### 6-savol: Latency va Throughput o'rtasidagi farq nima?
- **O'ylab ko'rish uchun:** Bitta mijozni kutish vaqti vs 1 soatda xizmat ko'rsatilgan jami mijozlar soni.
- **Kalit javob:** **Latency** — bitta alohida so'rovni bajarish (yoki birinchi javobni chiqarish) uchun ketadigan vaqt. **Throughput** — ma'lum bir vaqt birligi ichida (masalan, $1$ soniyada) tizim jami nechta so'rovni yoki nechta tokenni qayta ishlay olishi ko'rsatkichi.

### 7-savol: Nima uchun Monitoring va Checkpointing muhim?
- **O'ylab ko'rish uchun:** Minglab GPU'li klasterda nosozliklar tez-tez bo'lib turishini eslang.
- **Kalit javob:** **Monitoring** uskunalar harorati, xotira to'lishi, GPU bekor turishi yoki tarmoq xatolari kabi muammolarni katta uzilishga aylanmasidan oldin aniqlash va tizim samaradorligini saqlash uchun zarur. **Checkpointing** esa uzoq davom etadigan o'qitish jarayonining holatini muntazam saqlab boradi, shunda biror server yoki GPU ishdan chiqqanda haftalab qilingan mehnat yo'qolmaydi va ish to'xtagan joyidan davom ettiriladi.

---

## 10. Amaliy kichik mashqlar (5-darsni mustahkamlash)

### Mashq A: Moliyaviy tahlil — Local GPU vs Cloud GPU
Tasavvur qiling, siz AI loyihangiz uchun $24 \text{ GB}$ VRAM'li GPU kerak bo'ldi.
- **Local variant:** Shunday GPU'li tayyor kompyuter sotib olish narxi **$\$2\,400$** (elektr xarajatini hozircha hisobga olmaymiz).
- **Cloud variant:** Xuddi shunday GPU'ni bulutdan ijaraga olish narxi soatiga **$\$0.50$**.

Hisoblang:
1. Necha soat ishlagandan keyin Local GPU o'zini oqlaydi (bulut bilan narxi tenglashadi)?
2. Agar siz kuniga o'rtacha $2 \text{ soat}$ (oyiga $60 \text{ soat}$) shug'ullansangiz, 1 yil ichida qaysi variant arzonroq tushadi?
3. Agar siz modelni $24/7$ (oyiga $720 \text{ soat}$) ishlatadigan kichik startap bo'lsangiz, 1 yil ichida qaysi variant arzonroq?

*(Javobni tekshirish: 1) $\$2\,400 / \$0.50 = 4\,800 \text{ soat}$. 2) Kuniga $2 \text{ soat}$ bo'lsa yiliga $730 \text{ soat} \times \$0.50 = \$365$ — **Cloud GPU ancha arzon!** 3) $24/7$ bo'lsa yiliga $8\,760 \text{ soat} \times \$0.50 = \$4\,380$ — **Local GPU ancha arzon!**)*

### Mashq B: Monitoring detektivi!
Siz AI muhandisi sifatida o'qitish jarayonini monitoring panelida (Grafana) kuzatyapsiz va quyidagi 3 xil g'alati holatni ko'rdingiz. Har birida muammo qayerda bo'lishi mumkinligini toping:
1. **Holat 1:** `VRAM Usage = 85%`, `GPU Utilization = 15%`, `CPU Utilization = 100%`.
2. **Holat 2:** O'qitish birinchi 10 daqiqada juda tez ketdi, keyin `GPU Temp = 91°C` ga chiqdi va o'qitish tezligi $40\%$ ga tushib qoldi.
3. **Holat 3:** $8$-GPU li serverda `GPU 0..7` har birida `VRAM = 90%`, lekin har 2 soniyada `GPU Utilization` $100\%$ dan $0\%$ ga tushib, 1 soniya kutib yana $100\%$ ga chiqyapti, `Network Errors` esa oshib boryapti.

*(Javobni tekshirish: 1) **CPU Data-Loading Bottleneck** — CPU ma'lumot tayyorlab ulgurmayapti, GPU kutib o'tiribdi. 2) **Thermal Throttling** — sovutish tizimida muammo bor, GPU qizib ketib tezligini pasaytirgan. 3) **Tarmoq/Aloqa muammosi** — GPU'lar gradiyent almashish bosqichida nosoz tarmoq tufayli bir-birini kutib qolyapti!)*