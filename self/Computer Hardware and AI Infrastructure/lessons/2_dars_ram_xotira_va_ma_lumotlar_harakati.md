# 2-dars — RAM, Doimiy Xotira (Storage) va Ma'lumotlar Harakati

**Maqsad:** Kompyuterda ma'lumotlar qayerda saqlanishini, tezkor xotira (RAM) va doimiy xotira (SSD/HDD) bir-biridan qanday farq qilishini, xotira iyerarxiyasi nima uchun yaratilganini, **bandwidth** va **latency** tushunchalarini hamda Python'da katta fayl (dataset) ochilganda kompyuter ichida aynan nimalar sodir bo'lishini chuqur va sodda tilda o'rganish.

---

## Kirish: Nima uchun ma'lumotlarni saqlash va ko'chirish CPU tezligidan ham muhimroq bo'lishi mumkin?

1-darsda biz kompyuterning "miyasi" — **CPU** qanday ishlashini o'rgandik. Ehtimol, sizda shunday tasavvur uyg'ongandir: *"Agar eng kuchli CPU olsam, barcha dasturlarim uchib ishlaydi!"*

Lekin haqiqiy kompyuter muhandisligi va ayniqsa **AI/ML (Sun'iy intellekt va mashinaviy o'qitish)** dunyosida ko'pincha asosiy muammo hisoblash tezligi emas, balki **ma'lumotlarni protsessorga yetkazib berish tezligi va ularni sig'dirish hajmi** bo'ladi.

Tasavvur qiling, sizda soniyasiga $1000$ ta g'isht tera oladigan afsonaviy usta (CPU) bor. Lekin unga g'ishtlarni har daqiqada atigi $5$ tadan kichik aravachada tashib kelishyapti (sekin xotira). Usta qanchalik chaqqon bo'lmasin, vaqtining $99\%$ qismini g'isht kutib, qo'l qovushtirib o'tirish bilan o'tkazadi!

Zamonaviy AI muhandisligida bu muammo **Memory Wall (Xotira devori)** deb ataladi. Shuning uchun bu darsda biz ma'lumotlar qanday saqlanishi, qaysi xotira nima uchun xizmat qilishi va ma'lumotlar kompyuter ichida qanday harakatlanishini poydevordan boshlab, har bir detaligacha tushunib olamiz.

---

## 1. RAM — Random Access Memory (Tezkor xotira)

### RAM nima?

**RAM (Random Access Memory — Tasodifiy murojaatli xotira)** — bu kompyuterning **qisqa muddatli ishchi xotirasidir**. Ayni damda ishlab turgan operatsion tizim qismlari, ochiq dasturlar (brauzer, VS Code, Python) va qayta ishlanayotgan ma'lumotlar aynan RAM ichida turadi.

Nima uchun uning nomi **"Random Access" (Tasodifiy murojaatli)**?
Eski magnit lentalarda (kassetalarda) 10-qo'shiqni eshitish uchun avval 1 dan 9 gacha bo'lgan qo'shiqlarni aylantirib o'tish kerak edi (bu *ketma-ket murojaat* deyiladi). RAM'da esa xotiraning istalgan manzilidagi ma'lumotga — xoh u boshida bo'lsin, xoh o'rtasida, xoh oxirida — bir xil va nihoyatda qisqa vaqt ichida to'g'ridan-to'g'ri yetib borish mumkin.

**Hayotiy o'xshatish:**
1-darsdagi oshxona misolini eslaylik:
- **SSD / HDD** — bu katta omborxona yoki muzlatgich. U yerda bir oylik oziq-ovqat bor.
- **RAM** — bu oshpazning (CPU'ning) oldidagi **ish stoli**. Oshpaz ovqat pishirishni boshlaganda, kerakli barcha masalliqlarni muzlatgichdan olib, shu stolga qo'yadi. Stol qanchalik katta bo'lsa, oshpaz bir vaqtda shuncha ko'p masalliqni yoyib qo'yib, bir nechta taomni bemalol pishira oladi.

**AI/ML misoli:**
Siz Python'da Pandas kutubxonasi orqali katta jadvalni (datasetni) ochdingiz:
```python
import pandas as pd
df = pd.read_csv("dataset.csv")
```
Bu kod ishlagan zahoti operatsion tizim o'sha faylni SSD/HDD dan o'qib, **RAM** ga yuklaydi. Endi siz jadvalni filtrlasangiz, o'rtacha qiymatini hisoblasangiz yoki ustunlarni o'zgartirsangiz, CPU barcha amallarni doimiy diskda emas, balki aynan RAM'dagi nusxa ustida bajaradi.

---

### RAM bilan bog'liq 6 ta eng muhim tushuncha

Do'konda kompyuter yoki server tanlayotganda RAM haqida shunday yozuvlarni ko'rasiz:
*"$32 \text{ GB}$ ($2 \times 16 \text{ GB}$) DDR5-$5600 \text{ MT/s}$ CL36 Dual-Channel"*.
Keling, bu sirli yozuvlarning har birini sodda qilib tushunib olaylik.

#### 1.1. Volatile Memory (O'zgaruvchan / Elektrga bog'liq xotira)
RAM — bu **volatile (uchuvchan/o'zgaruvchan)** xotiradir. Bu degani, kompyuterdan elektr toki uzilganda (yoki kompyuter o'chirilganda, qayta yuklanganda), RAM ichidagi barcha ma'lumotlar **butunlay o'chib ketadi**.

Nima uchun RAM elektrga bog'liq qilib yaratilgan? Chunki zamonaviy RAM (DRAM — Dynamic RAM) ma'lumotlarni milliardlab mikroskopik kondensatorlarda elektr zaryadi ko'rinishida saqlaydi. Zaryad bor = $1$, zaryad yo'q = $0$. Bu texnologiya nihoyatda tez ishlashga imkon beradi, lekin zaryadni ushlab turish uchun doimiy elektr toki va soniyasiga ko'p marta yangilab turish (refresh) talab etiladi. Elektr o'chishi bilan zaryadlar yo'qoladi va xotira tozalanadi.

*Amaliy saboq:* Shuning uchun Word'da matn yozayotganda yoki Jupyter Notebook'da kod yozib natija olganda **"Save" (Saqlash)** tugmasini bosish muhim! Saqlash tugmasini bosmaguningizcha, mehnatingiz faqat RAM'da turadi. Chiroq o'chib qolsa, RAM tozalanadi va saqlanmagan ma'lumotlar yo'qoladi. Saqlash tugmasini bosganingizda esa ma'lumot RAM'dan doimiy xotiraga (SSD/HDD) yoziladi.

#### 1.2. Capacity (Hajm)
RAM hajmi odatda **Gigabayt ($\text{GB}$)** da (katta serverlarda esa **Terabayt ($\text{TB}$)** da) o'lchanadi.
Hajm qanchalik katta bo'lsa, bir vaqtning o'zida shuncha ko'p dastur, brauzer oynalari (tablar) va kattaroq ma'lumotlar to'plamlari RAM'ga sig'adi.

Bugungi kunda turli vazifalar uchun taxminiy RAM hajmlari:
- **$8 \text{ GB}$:** Oddiy kundalik ishlar (brauzer, matn terish, kichik dasturlar). Zamonaviy AI/ML va ko'p dastur ochib ishlash uchun odatda kamlik qiladi.
- **$16 \text{ GB}$:** Talabalar, dasturchilar va boshlang'ich ML loyihalari uchun yaxshi standart.
- **$32 \text{ GB}$ – $64 \text{ GB}$:** Katta datasetlar, Docker konteynerlari, lokal modellar va jiddiy muhandislik ishlari uchun qulay.
- **$256 \text{ GB}$ – $2 \text{ TB}+$:** AI data-markazlaridagi serverlar uchun. Ular ulkan ma'lumotlarni tezkor qayta ishlash va bir nechta GPU'ni ma'lumot bilan uzluksiz ta'minlash uchun shuncha katta RAM ishlatadi.

#### 1.3. Speed / Bandwidth (Tezlik va o'tkazuvchanlik qobiliyati)
RAM tezligi uning bir soniyada qancha ma'lumotni CPU'ga uzata olishi yoki qabul qila olishini bildiradi.
- Ko'pincha RAM modulida **$3200 \text{ MT/s}$** yoki **$5600 \text{ MT/s}$** (Megatransfers per second — soniyasiga millionlab uzatishlar; ba'zan marketingda shartli ravishda $\text{MHz}$ deb ham yoziladi) ko'rsatkichi beriladi.
- Umumiy ma'lumot oqimi tezligi esa **$\text{GB/s}$** (soniyasiga gigabayt) da o'lchanadi. Masalan, zamonaviy uy kompyuterida RAM bandwidth ko'rsatkichi $40 \text{ GB/s}$ dan $90 \text{ GB/s}$ gacha, kuchli serverlarda esa $300 \text{ GB/s}$ – $500 \text{ GB/s}$ gacha yetishi mumkin.

Yuqori bandwidth ayniqsa katta massivlar, rasmlar va jadvallar ustida tinimsiz hisob-kitob qiladigan AI va ilmiy hisoblash dasturlarida sezilarli yordam beradi.

#### 1.4. Latency (Kechikish)
**Latency** — bu CPU RAM'dan aniq bir ma'lumotni so'ragan paytdan boshlab, RAM o'sha ma'lumotni qaytarishni boshlagunicha o'tadigan kutish vaqtidir.

RAM xususiyatlarida **CL** (masalan, *CL16* yoki *CL36* — CAS Latency) degan yozuvni ko'rishingiz mumkin. Bu xotiraning javob berish uchun necha takt (sikl) kutishini bildiradi. Haqiqiy vaqt bilan hisoblaganda, zamonaviy RAM kechikishi odatda **$10 \text{ ns}$ dan $100 \text{ ns}$ gacha** (nanosekund — soniyaning milliarddan bir ulushi) bo'ladi.

*Muhim:* Tezlik (bandwidth) yuqori bo'lsa ham, agar kechikish (latency) katta bo'lsa, mayda-chuyda tasodifiy so'rovlarga javob olish sekinlashishi mumkin. (6-bo'limda bandwidth va latency farqini yanada batafsil ko'ramiz).

#### 1.5. Channels (Xotira kanallari)
CPU va RAM o'rtasida ma'lumot o'tadigan yo'laklarni **kanallar (channels)** deb ataymiz.

Tasavvur qiling, ikki shahar (CPU va RAM) o'rtasida avtomobil yo'li bor:
- **Single-Channel (1 kanalli):** Bitta katta RAM moduli (masalan, $1 \times 16 \text{ GB}$) o'rnatilgan. Yo'l faqat bitta polosali. Mashinalar (ma'lumotlar) bir qator bo'lib o'tishga majbur.
- **Dual-Channel (2 kanalli):** Ikkita bir xil RAM moduli (masalan, $2 \times 8 \text{ GB} = 16 \text{ GB}$) ona platadagi mos slotlarga o'rnatilgan. Endi yo'l ikki polosali! Bir vaqtning o'zida ikki barobar ko'p ma'lumot o'ta oladi (bandwidth deyarli $2\times$ oshadi).
- **Quad / 8 / 12-Channel:** Kuchli ishchi stansiyalar va AI serverlarida CPU bir vaqtda 8 ta yoki 12 ta kanal orqali RAM bilan gaplashadi, bu esa ma'lumot uzatish tezligini ulkan darajaga olib chiqadi.

*Amaliy maslahat:* Agar kompyuter yig'ayotgan yoki yangilayotgan bo'lsangiz, bitta $16 \text{ GB}$ RAM o'rniga ikkita $8 \text{ GB}$ (yoki bitta $32 \text{ GB}$ o'rniga ikkita $16 \text{ GB}$) olish deyarli har doim yaxshiroq tezlik beradi, chunki **Dual-Channel** rejimi ishga tushadi!

#### 1.6. DDR avlodi (DDR Generation)
**DDR** — *Double Data Rate* degani (har bir soat siklida ma'lumotni ikki marta — ko'tarilishda ham, tushishda ham uzatadi).
Bugungi kunda eng keng tarqalgan avlodlar:
- **DDR4:** Ko'p yillardan beri standart bo'lib kelgan, arzon va ishonchli.
- **DDR5:** Yangi avlod. Yuqori tezlik (bandwidth), kattaroq maksimal modul hajmi va yaxshiroq energiya boshqaruviga ega.

**Muhim qoida:** DDR4 va DDR5 bir-biriga **fizik jihatdan ham, elektrik jihatdan ham mos kelmaydi!** Ularning pastki qismidagi tishcha (kesik) joyi har xil. Siz DDR5 RAM'ni DDR4 ona platasiga o'rnata olmaysiz. Ona plata va CPU aynan o'sha DDR avlodini qo'llab-quvvatlashi shart.

---

### Nima uchun RAM hajmi bunchalik muhim? Paging va Swapping nima?

Tasavvur qiling, kompyuteringizda $8 \text{ GB}$ RAM bor. Siz Chrome'da 25 ta oyna ochdingiz, VS Code yoqilgan, yana Python'da $6 \text{ GB}$ li datasetni ochishga harakat qilyapsiz. Jami talab qilinayotgan xotira $12 \text{ GB}$ bo'lib ketdi, lekin sizda bor-yo'g'i $8 \text{ GB}$ RAM bor!

Nima sodir bo'ladi? Operatsion tizim (Windows, Linux, macOS) dasturni darhol o'chirib tashlamaslik uchun aqlli, lekin sekin bir hiyla ishlatadi. Bunga **Paging (sahifalash)** yoki **Swapping (almashtirish)** deyiladi (Windows'da *Pagefile*, Linux'da *Swap space* deb ataladi).

**Bu jarayon qanday kechadi?**
1. Operatsion tizim RAM to'lib qolganini ko'radi.
2. U RAM'da turgan, lekin ayni soniyada ishlatilmayotgan eski ma'lumot bo'laklarini (sahifalarini — *memory pages*) vaqtincha **SSD yoki HDD** ga ko'chirib qo'yadi.
3. Bo'shagan RAM joyiga yangi kerakli ma'lumotlarni yuklaydi.
4. Agar siz haligi eski dasturga qaytsangiz, OS uni yana SSD/HDD dan o'qib RAM'ga qaytaradi va boshqa narsani diskka chiqarib yuboradi.

**Muammo nimada?**
SSD va ayniqsa HDD, RAM'ga qaraganda **o'nlab, yuzlab va minglab marta sekinroq!**
Agar dastur RAM'dan ancha ko'p xotira talab qilsa, kompyuter tinimsiz ravishda ma'lumotlarni RAM va disk o'rtasida u yoqdan-bu yoqqa tashish bilan ovora bo'lib qoladi. Bunga kompyuter ilmida **Thrashing** deyiladi. Natijada:
- Sichqoncha kursori ham qotib qoladi;
- Dastur 10 soniyada bajarishi kerak bo'lgan ishni 20 daqiqada bajaradi;
- Agar swap joyi ham to'lib ketsa, operatsion tizim (masalan, Linux'dagi *OOM Killer — Out Of Memory Killer*) dasturni majburan yopib tashlaydi va siz mashhur **`MemoryError`** yoki **`Killed`** xatosini ko'rasiz!

AI/ML talabalari katta jadvallar bilan ishlaganda aynan shu sababli kompyuter qotishi yoki kernel qayta yuklanishi (*"The kernel appears to have died"*) muammosiga tez-tez duch kelishadi.

![RAM (tezkor xotira) tuzilishi, asosiy ko'rsatkichlari, kanallari va Paging/Swapping jarayoni](../images/2-lesson/1-rasm.jpg)

---

## 2. SSD — Solid State Drive (Qattiq holatdagi disk)

### SSD nima?

**SSD (Solid State Drive)** — bu kompyuter o'chirilganda ham barcha fayllarni saqlab qoladigan **uzoq muddatli doimiy xotira** (non-volatile storage) qurilmasidir.

Nima uchun "Solid State" (qattiq holatdagi) deyiladi? Chunki uning ichida hech qanday aylanuvchi disk, motor yoki harakatlanuvchi mexanik qism yo'q. U ma'lumotlarni **NAND Flash** deb ataladigan maxsus yarimo'tkazgichli mikrosxemalarda (xuddi katta va juda rivojlangan fleshka kabi) elektron tarzda saqlaydi.

### SSD ning asosiy afzalliklari

1. **Fayllarga juda tezkor kirish:** Katta fayllarni, dasturlarni va AI datasetlarini soniyalar ichida ochish va nusxalash mumkin.
2. **Tizimning tez yuklanishi:** SSD o'rnatilgan kompyuterda Windows yoki Linux odatda $5$–$15$ soniyada yonadi (eski HDD'da bu $1$–$2$ daqiqa vaqt olishi mumkin edi).
3. **Harakatlanuvchi mexanik qismlar yo'qligi:** Shovqin chiqarmaydi, kamroq elektr yeydi va noutbukni ko'tarib yurganda silkinish yoki yengil zarbalardan ma'lumot buzilib ketish xavfi ancha past.
4. **Past kechikish (Low access latency):** Diskdagi turli joylarga sochilib ketgan minglab kichik fayllarni (masalan, kompyuter ko'rishi — Computer Vision uchun $100\,000$ ta kichik rasm faylini) o'qishda SSD HDD'dan o'nlab marta tezroq ishlaydi.

---

### SSD turlari va ulanish interfeyslari (Juda muhim farq!)

Ko'pchilik *"Menda SSD bor, demak u eng tezkor"* deb o'ylaydi. Aslida SSD'larning o'zi ham ulanish usuli va protokoliga ko'ra tezlikda bir-biridan **10 barobargacha** farq qilishi mumkin!

Keling, uchta asosiy atamani aniq ajratib olaylik: **SATA**, **NVMe** va **M.2**.

#### 1. SATA SSD
- **SATA (Serial ATA)** — bu dastlab eski mexanik HDD'lar uchun yaratilgan ulanish interfeysidir.
- SATA SSD odatda $2.5$ dyuymli kichik to'rtburchak quti shaklida bo'ladi va ona plataga SATA kabeli orqali ulanadi (ba'zan M.2 shaklida ham chiqadi).
- **Tezlik chegarasi:** SATA III standarti maksimal **$\approx 550\text{–}600 \text{ MB/s}$** tezlik bilan cheklangan. Bu oddiy HDD'dan ($100\text{–}150 \text{ MB/s}$) ancha tez, lekin zamonaviy NVMe SSD'larga nisbatan ancha sekin.

#### 2. NVMe SSD
- **NVMe (Non-Volatile Memory Express)** — bu maxsus tezkor flash-xotiralar uchun noldan yaratilgan aloqa **protokoli**dir.
- NVMe SSD eski SATA yo'lidan emas, balki to'g'ridan-to'g'ri yuqori tezlikdagi **PCIe (Peripheral Component Interconnect Express)** liniyalari orqali CPU bilan bog'lanadi (xuddi GPU kabi!).
- **Tezlik:** PCIe avlodiga qarab nihoyatda yuqori:
  - PCIe 3.0 NVMe: **$\approx 3\,000\text{–}3\,500 \text{ MB/s}$** ($3.5 \text{ GB/s}$)
  - PCIe 4.0 NVMe: **$\approx 5\,000\text{–}7\,500 \text{ MB/s}$** ($7.5 \text{ GB/s}$)
  - PCIe 5.0 NVMe: **$\approx 10\,000\text{–}14\,000 \text{ MB/s}$** ($14 \text{ GB/s}$!)
- Ko'rib turibsizki, zamonaviy NVMe SSD oddiy SATA SSD'dan **$6$ dan $20$ barobargacha** tezroq bo'lishi mumkin! AI ma'lumotlar to'plamlarini tez o'qish va katta model checkpoint'larini saqlash uchun NVMe SSD eng yaxshi tanlovdir.

#### 3. M.2 — Bu tezlik emas, balki SHAKL (Form Factor)!
Eng ko'p adashtiriladigan nuqta mana shu: **M.2 — bu fizik shakl va o'lcham standarti (form factor)**dir. M.2 SSD tashqi ko'rinishidan kichkina saqich o'ramiga (odatda eni $22 \text{ mm}$, uzunligi $80 \text{ mm}$ — *M.2 2280*) o'xshaydi va to'g'ridan-to'g'ri ona platadagi M.2 uyasiga qotiriladi.

**DIQQAT:** M.2 shaklidagi disk ichkarida ikki xil texnologiyadan birini ishlatishi mumkin:
- **M.2 SATA SSD:** Tashqi ko'rinishi zamonaviy M.2, lekin ichki aloqasi eski SATA ($\approx 550 \text{ MB/s}$).
- **M.2 NVMe SSD:** Tashqi ko'rinishi M.2, ichki aloqasi PCIe/NVMe ($3\,500\text{–}14\,000 \text{ MB/s}$).

**O'xshatish:** "M.2" degani bu xuddi *"qizil sport mashinasi kuzovi"* degani. Kuzov (shakl) bir xil bo'lishi mumkin, lekin uning kapoti ostida oddiy shahar dvigateli (**SATA**) ham, haqiqiy poyga dvigateli (**NVMe**) ham turgan bo'lishi mumkin. Shuning uchun **M.2 har doim ham NVMe degani emas!** Sotib olayotganda har doim **NVMe / PCIe** yozuvi bor-yo'qligini tekshirish kerak.

---

## 3. HDD — Hard Disk Drive (Qattiq magnit disk)

### HDD nima va u qanday ishlaydi?

**HDD (Hard Disk Drive)** — bu o'nlab yillar davomida kompyuterlarda ishlatilib kelinayotgan, ma'lumotlarni **magnit usulda** saqlovchi uzoq muddatli xotira qurilmasidir.

Agar HDD ning metall qopqog'ini ochib qarasangiz (buni ishlaydigan diskda hech qachon qilmang, chang kirsa buziladi!), uning ichida quyidagilarni ko'rasiz:
- **Aylanuvchi plastinkalar (Platters):** Oynadek silliq, usti magnit qatlam bilan qoplangan bir nechta metall yoki shisha disklar. Ular elektr motor yordamida daqiqasiga **$5\,400$** yoki **$7\,200$ marta** (RPM) aylanadi.
- **O'qish/yozish kallagi (Read/Write Head):** Xuddi eski plastinka (grammofon) ignasiga o'xshash harakatlanuvchi mexanik qo'l uchida turadi. U disk yuzasiga tegmasdan (soch tolasidan ham ming marta ingichka masofada) uchib yurib, magnit qutblarini o'qiydi yoki o'zgartiradi.

### HDD ning afzalliklari

Agar SSD shunchalik tez bo'lsa, nega HDD haligacha butunlay yo'qolib ketmagan?
1. **Har bir gigabayt (yoki terabayt) uchun arzon narx:** Katta hajmlar (masalan, $8 \text{ TB}$, $16 \text{ TB}$, $24 \text{ TB}$) kerak bo'lganda, HDD narxi xuddi shunday hajmdagi SSD narxidan ancha arzon bo'ladi.
2. **Arxivlar va zaxira nusxalar (Backups) uchun qulay:** Har kuni tezkor ochish shart bo'lmagan ulkan video arxivlar, eski loyihalar, xom (raw) ma'lumotlar zaxiralari va data-markazlardagi "sovuq xotira" (cold storage) uchun HDD haligacha juda foydali.

### HDD ning kamchiliklari

1. **Sekin tasodifiy murojaat (Slow Random Access):** Biror faylni o'qish uchun mexanik qo'l jismonan diskning kerakli yo'lakchasiga siljishi (*seek time*) va aylanayotgan diskning kerakli qismi kallak ostiga kelishini kutishi (*rotational latency*) kerak. Bu millisekundlar ($5\text{–}15 \text{ ms}$) vaqt oladi — elektronika olamida bu butun bir abadiyatdek gap!
2. **Harakatlanuvchi mexanik qismlar:** Motor va podshipniklar vaqt o'tishi bilan eskiradi, ishlayotganda shovqin va tebranish chiqaradi.
3. **Fizik zarbaga sezgirlik:** Ishlab turgan HDD (masalan, yoqiq noutbuk yoki tashqi qattiq disk) stoldan tushib ketsa yoki qattiq turtilsa, o'qish kallagi aylanayotgan plastinkaga urilib, uni tirnab yuborishi (*head crash*) va barcha ma'lumotlar butunlay yo'qolishi mumkin.

![SSD (SATA, NVMe, M.2) va HDD tuzilishi hamda tezlik bo'yicha taqqoslanishi](../images/2-lesson/2-rasm%20ssd.jpg)

---

## 4. RAM vs SSD vs HDD — To'liq taqqoslash

Yangi boshlovchilar eng ko'p qiladigan xatolardan biri — **RAM va doimiy xotirani (SSD/HDD) faqat gigabayt hajmiga qarab solishtirishdir**. Masalan: *"Mening kompyuterimda $512 \text{ GB}$ SSD bor, lekin atigi $16 \text{ GB}$ RAM bor — nega RAM buncha kam?"*

Ular raqobatchi emas, ularning **vazifasi mutlaqo har xil**. Quyidagi jadvalga diqqat bilan qarang:

| Xususiyat | RAM (Tezkor xotira) | SSD (Flash disk) | HDD (Magnit disk) |
| :--- | :--- | :--- | :--- |
| **Asosiy vazifasi** | Faol ishchi xotira (ayni damdagi ishlar) | Uzoq muddatli tezkor saqlash | Uzoq muddatli arzon saqlash |
| **Elektrsiz ma'lumotni saqlaydimi?** | **Yo'q** (Volatile) | **Ha** (Non-volatile) | **Ha** (Non-volatile) |
| **Odatiy tezligi** | **Juda tez** ($30\text{–}100+\text{ GB/s}$) | **Tez** ($0.5\text{–}14 \text{ GB/s}$) | **Sekin** ($0.1\text{–}0.25 \text{ GB/s}$) |
| **Kechikish (Latency)** | Nanosekundlar ($\approx 10\text{–}100 \text{ ns}$) | Mikrosekundlar ($\approx 20\text{–}100 \text{ }\mu\text{s}$) | Millisekundlar ($\approx 5\text{–}15 \text{ ms}$) |
| **Harakatlanuvchi qismlar bormi?** | Yo'q | Yo'q | **Ha** (aylanuvchi disk va kallak) |
| **1 GB uchun narxi** | Qimmat | O'rtacha | Arzon |
| **Asosiy qo'llanilishi** | Ishlayotgan dasturlar, OS, ochiq datasetlar | OS, dasturlar, loyihalar, faol AI datasetlari | Arxivlar, katta fayllar, zaxira nusxalar (backups) |

**Eslab qolish uchun sodda formula:**
- **HDD/SSD** = Sizning **kitob javoningiz** (u yerda yuzlab kitoblar uzoq yillar turadi).
- **RAM** = Sizning **o'quv stolingiz** (hozir o'qiyotgan 2–3 ta kitobingiz shu yerda ochiq turadi).
- Kitob javoningiz qanchalik ulkan bo'lmasin ($2 \text{ TB}$ SSD), agar o'quv stolingiz juda kichkina bo'lsa ($4 \text{ GB}$ RAM), katta xaritani yoyib ishlay olmaysiz!

![Kompyuter xotira arxitekturasi: ma'lumotlar oqimi, iyerarxiya va uchuvchanlik xususiyatlari](../images/2-lesson/lesson-02-data-movement-bandwidth-latency.png)

---

## 5. Xotira iyerarxiyasi (Memory Hierarchy)

Sizda tabiiy savol tug'ilishi mumkin: *"Nima uchun kompyuterda bitta juda tez, juda katta va elektr o'chganda ham o'chmaydigan yagona xotira qilib qo'yishmaydi? Nega buncha ko'p tur: registr, L1/L2/L3 kesh, RAM, SSD, HDD?"*

Javob fizika va iqtisodiyotning qattiq qonunida yotadi:
**Hozirgi texnologiyalarda bir vaqtning o'zida HAM eng tez, HAM eng katta hajmli, HAM eng arzon bo'lgan yagona xotira turi mavjud emas.**

- Agar siz $1 \text{ TB}$ hajmli L1 kesh darajasidagi xotira yasamoqchi bo'lsangiz, u nafaqat millionlab dollar turadi, balki jismoniy o'lchami shu qadar katta bo'lib ketadiki, elektr signali uning bir chetidan ikkinchi chetiga yetib borguncha u baribir "sekin" bo'lib qoladi!
- Aksincha, arzon va katta hajmli xotira (HDD) esa CPU tezligiga qaraganda millionlab marta sekin.

Shuning uchun kompyuter muhandislari **Xotira iyerarxiyasi (Memory Hierarchy)** deb ataladigan piramida tizimini o'ylab topishgan:

```text
Eng tez, eng kichik, har bir bayti eng qimmat
                 CPU Registers (Registrlar)
                      |
                   CPU Cache (L1, L2, L3)
                      |
                     RAM (Tezkor xotira)
                      |
                 SSD / NVMe (Flash saqlash)
                      |
                     HDD (Magnit saqlash)
Eng sekin, odatda eng katta, har bir bayti eng arzon
```

*(Eslatma: Bu umumiy konseptual yo'riqnoma bo'lib, har bir aniq qurilma modeli uchun mutlaq reyting emas, lekin deyarli barcha zamonaviy kompyuterlar aynan shu tamoyil asosida qurilgan).*

![Xotira iyerarxiyasi piramidasi: tezkor uchuvchan va doimiy xotira qatlamlari](../images/2-lesson/lesson-02-memory-hierarchy-architecture.png)

### Har bir qavatning tezligini "Inson vaqti" o'lchovida tasavvur qiling!

Nanosekund ($10^{-9} \text{ s}$), mikrosekund ($10^{-6} \text{ s}$) va millisekund ($10^{-3} \text{ s}$) raqamlarini miyamizda his qilish qiyin. Keling, ularni oddiy inson vaqtiga o'giramiz! Tasavvur qiling, CPU registridan ma'lumot olish atigi **$1 \text{ soniya}$** vaqt oladi:

1. **CPU Registers (Registrlar):** CPU yadrosining qoq markazidagi eng mitti uyachalar (atigi bir necha yuz bayt). Ayni lahzada qo'shilayotgan ikkita son shu yerda turadi.
   - Haqiqiy vaqt: $\approx 0.3\text{–}1 \text{ ns}$
   - *Inson vaqtida:* **$1 \text{ soniya}$** (qo'lingizdagi qalamga qarash).

2. **CPU Cache (L1, L2, L3):**
   - Haqiqiy vaqt: L1 $\approx 1\text{–}4 \text{ ns}$, L2 $\approx 4\text{–}12 \text{ ns}$, L3 $\approx 15\text{–}40 \text{ ns}$.
   - *Inson vaqtida:* **$3 \text{ soniya}$ dan $40 \text{ soniya}$ gacha** (cho'ntagingizdan yoki stol tortmasidan qog'oz olish).

3. **RAM (Tezkor xotira):**
   - Haqiqiy vaqt: $\approx 60\text{–}100 \text{ ns}$.
   - *Inson vaqtida:* **$\approx 2\text{–}3 \text{ daqiqa}$** (qo'shni xonaga chiqib hujjat olib kelish).

4. **NVMe SSD:**
   - Haqiqiy vaqt: $\approx 20\text{–}100 \text{ }\mu\text{s}$ ($20\,000\text{–}100\,000 \text{ ns}$).
   - *Inson vaqtida:* **$\approx 1 \text{ kun}$** (boshqa shaharga borib kelish).

5. **HDD (Mexanik disk):**
   - Haqiqiy vaqt: $\approx 5\text{–}10 \text{ ms}$ ($5\,000\,000\text{–}10\,000\,000 \text{ ns}$).
   - *Inson vaqtida:* **$\approx 2\text{–}4 \text{ oy}$** (kema orqali boshqa qit'adan buyurtma kutish!).

Mana shu taqqoslashni bir marta ko'rganingizdan so'ng, nima uchun RAM to'lib qolib kompyuter HDD/SSD ga "swapping" qilganda tizim falaj bo'lib qolishini darhol tushunasiz! Qo'shni xonadan $2$ daqiqada narsa olib kelish o'rniga, har safar $1$ kun yoki $3$ oy kutishga to'g'ri keladi!

### Nima uchun bu iyerarxiya amalda juda yaxshi ishlaydi?
Dasturlar odatda **mahalliylik tamoyili (Locality of Reference)** ga bo'ysunadi:
- Agar dastur hozir biror ma'lumotni ishlatgan bo'lsa, katta ehtimol bilan yaqin soniyada yana o'sha ma'lumotni ishlatadi (masalan, `for` sikli ichidagi o'zgaruvchi).
- Agar dastur massivning $i$-elementini o'qigan bo'lsa, katta ehtimol bilan keyingi qadamda $i+1$-elementini o'qiydi.

Shuning uchun kompyuter "eng ko'p kerak bo'layotgan" ma'lumotlarni yuqoriga (Kesh va RAM'ga) olib chiqib qo'yadi, "kam kerak bo'ladigan" ulkan ma'lumotlarni esa pastda (SSD va HDD'da) arzon saqlaydi. Natijada foydalanuvchiga kompyuterda go'yo **ham juda katta (SSD hajmidek), ham juda tez (Kesh tezligidek)** xotira borga o'xshab tuyuladi!

![RAM, SSD va HDD taqqoslanishi hamda xotira iyerarxiyasining inson vaqtidagi ko'rinishi](../images/2-lesson/3-rasm%20memory%20iyerxeyasi.jpg)

---

## 6. Bandwidth va Latency — Ma'lumot harakatining ikki o'lchovi

Kompyuter hardware, tarmoqlar va AI infratuzilmasini tushunish uchun ikkita so'zni bir-biridan pichoq bilan kesgandek aniq ajrata olishingiz shart: **Bandwidth** va **Latency**. Ko'pchilik bu ikkisini bitta so'z — "tezlik" deb ataydi va natijada katta xatolarga yo'l qo'yadi.

### Bandwidth (O'tkazuvchanlik qobiliyati) nima?

**Bandwidth** — bu ma'lum bir vaqt birligi ichida (odatda $1 \text{ soniya}$ da) bir joydan ikkinchi joyga uzatilishi mumkin bo'lgan **ma'lumotlar hajmidir**.

O'lchov birliklari:
- Xotira va disklar uchun: **$\text{MB/s}$** (soniyasiga megabayt) yoki **$\text{GB/s}$** (soniyasiga gigabayt).
- Tarmoqlar (internet/klaster) uchun: **$\text{Mbps}$** (soniyasiga megabit) yoki **$\text{Gbps}$** (soniyasiga gigabit). *(Eslatma: $1 \text{ Bayt} = 8 \text{ bit}$).*

**O'xshatish:**
- Katta shosse yo'lining **eni (polosalar soni)** — bu bandwidth. $10$ polosali yo'ldan bir daqiqada juda ko'p mashina o'ta oladi.
- Suv quvurining **diametri (kengligi)** — bu bandwidth. Yo'g'on quvurdan soniyasiga ko'p litr suv oqib chiqadi.

### Latency (Kechikish) nima?

**Latency** — bu ma'lumot olish uchun so'rov yuborilgan lahzadan boshlab, **birinchi javob (birinchi bayt)** kela boshlagunicha o'tadigan kutish vaqtidir.

O'lchov birliklari: **$\text{ns}$** (nanosekund), **$\mu\text{s}$** (mikrosekund) yoki **$\text{ms}$** (millisekund).

**O'xshatish:**
- Siz shahardan boshqa shaharga bitta xat yubordingiz. O'sha bitta xat manzilga yetib borguncha ketgan vaqt — bu **latency**.
- Suv kranini ochganingizda, birinchi tomchi suv oqib chiqquncha o'tgan vaqt — bu **latency**.

---

### Yuqori Bandwidth, lekin yuqori Latency bo'lishi mumkinmi? (Mashhur misol)

Ha! Tizimda bandwidth juda katta bo'lishi, ammo latency tufayli baribir sezilarli kechikishlar bo'lishi mumkin.

**Yuk mashinasi vs Sport mashinasi o'xshatishi:**
Toshkentdan Samarqandga ($\approx 300 \text{ km}$) ma'lumot yetkazish kerak deb tasavvur qiling:
1. **1-usul (Sport mashinasi / Optik tolali aloqa):** Bitta kichik fleshkani (yoki paketni) $3$ soatda (yoki internetda $10 \text{ ms}$ da) yetkazadi. **Latency past**, lekin bir safarda ko'p narsa olib ketolmaydi.
2. **2-usul (Qattiq disklar bilan to'ldirilgan ulkan yuk mashinasi):** Yuk mashinasiga $1000$ ta $20 \text{ TB}$ li qattiq disk ($20\,000 \text{ TB} = 20 \text{ Petabayt}$!) ortildi. Yuk mashinasi Samarqandga $5$ soatda ($18\,000 \text{ soniya}$ da) yetib boradi.
   - Keling, uning **Bandwidth** ini hisoblaymiz:
     $$\text{Bandwidth} = \frac{20\,000\,000 \text{ GB}}{18\,000 \text{ s}} \approx 1\,111 \text{ GB/s}$$
     Bu hatto eng zamonaviy uy internetidan minglab marta katta **bandwidth**!
   - Lekin uning **Latency** si qancha? **$5 \text{ soat}$!** Siz bitta kichik `"Salom"` xabarini yuborsangiz ham, javob olish uchun $5$ soat kutishingiz kerak!

**AI/ML muhandisligida bu nima uchun muhim?**
- **Katta neyron tarmoqni o'qitishda (Training):** Biz millionlab rasmlar yoki milliardlab matn tokenlarini tinimsiz xotiradan protsessorga (va GPU'ga) haydashimiz kerak. Bu yerda eng muhimi — **yuqori Bandwidth** (keng quvur).
- **Foydalanuvchi bilan jonli suhbatda (Real-time Inference, masalan ChatGPT yoki ovozli yordamchi):** Foydalanuvchi savol berganda, birinchi so'z ekranda iloji boricha tezroq paydo bo'lishi kerak. Bu yerda **past Latency** hayotiy ahamiyatga ega.

---

## 7. Amaliy misol: Python'da $5 \text{ GB}$ li CSV faylni yuklash

Keling, shu paytgacha o'rgangan barcha nazariy bilimlarimizni bitta real AI/ML stsenariysida sinab ko'ramiz.

Tasavvur qiling, siz ma'lumotlar tahlilchisi yoki ML muhandisisiz. Kompyuteringizda **$5 \text{ GB}$ hajmli `transactions.csv`** fayli bor va siz Python'da quyidagi kodni ishga tushirdingiz:

```python
import pandas as pd

df = pd.read_csv("transactions.csv")
df_filtered = df[df["amount"] > 100]
summary = df_filtered.groupby("category")["amount"].mean()
summary.to_csv("summary.csv")
```

Keling, bu 4 qator oddiy Python kodi ortida kompyuter hardware'ida nimalar sodir bo'lishini qadam-baqadam kuzatamiz:

### 1-qadam: Fayl doimiy xotirada (SSD yoki HDD) turibdi
`transactions.csv` fayli kompyuter o'chiq paytda ham SSD yoki HDD ichida $0$ va $1$ lar (matn belgilari) ko'rinishida saqlanadi.

Keling, shu $5 \text{ GB}$ ($5\,000 \text{ MB}$) faylni shunchaki diskdan o'qib olish uchun qancha vaqt ketishini taxminan hisoblab ko'ramiz ($\text{Vaqt} = \frac{\text{Hajm}}{\text{Tezlik}}$):
- **Eski HDD** ($\approx 100 \text{ MB/s}$): $\frac{5\,000}{100} = 50 \text{ soniya}$ (faqat diskdan o'qishning o'zi!).
- **SATA SSD** ($\approx 500 \text{ MB/s}$): $\frac{5\,000}{500} = 10 \text{ soniya}$.
- **PCIe 4.0 NVMe SSD** ($\approx 5\,000 \text{ MB/s}$): $\frac{5\,000}{5\,000} = 1 \text{ soniya}$!

*(Albatta, haqiqiy hayotda CSV faylni matndan sonlarga o'girish — parsing qilish uchun CPU ham vaqt sarflaydi, lekin disk tezligi qanchalik katta farq qilishini darhol ko'rishingiz mumkin).*

### 2-qadam: Python faylni o'qiydi
Python operatsion tizimga murojaat qiladi. OS disk kontrolleri orqali fayl bloklarini SSD/HDD dan o'qib, dastlab o'zining xotira buferlariga, u yerdan esa Python jarayoniga uzata boshlaydi.

### 3-qadam: Operatsion tizim va Python ma'lumotlar hamda oraliq obyektlar uchun RAM ajratadi
**ENG MUHIM SAVOL:** Agar CSV faylning diskdagi hajmi **$5 \text{ GB}$** bo'lsa, u RAM'da ham aynan **$5 \text{ GB}$** joy egallaydimi?

**YO'Q! Ko'pincha RAM'da $10 \text{ GB}$, $15 \text{ GB}$ va hatto $25 \text{ GB}$ gacha joy talab qilinishi mumkin!**

Nima uchun $5 \text{ GB}$ fayl RAM'da bir necha barobar ko'p joy egallaydi? Buning 4 ta aniq texnik sababi bor:

1. **Matnni tahlil qilish (Parsing) va Python obyektlari og'irligi (Overhead):**
   CSV fayl — bu oddiy matn. Masalan, `"A"` harfi CSV'da atigi $1 \text{ bayt}$ joy egallaydi. Lekin Python'da oddiy bitta matn satri (`str` obyekti) nafaqat harfning o'zini, balki o'zining turi, uzunligi va xotira manzili haqidagi qo'shimcha xizmat ma'lumotlarini (metadata) ham saqlaydi — natijada $1 \text{ bayt}$ lik matn RAM'da **$50+$ bayt** joy egallab qo'yishi mumkin!
2. **Sonlarning xotiradagi kengayishi:**
   CSV faylda `5` soni atigi $1 \text{ bayt}$ (bitta belgi) joy egallaydi. Pandas uni o'qiganda odatda standart $64$-bitli butun son (`int64`) yoki suzuvchi nuqtali son (`float64`) sifatida saqlaydi. $64 \text{ bit} = 8 \text{ bayt}$! Demak, har bitta kichik son xotirada $8$ barobar kattalashib ketdi!
3. **Yuklash paytidagi vaqtinchalik buferlar:**
   Fayl o'qilayotganda RAM'da bir vaqtning o'zida ham xom matn bo'laklari, ham yangi qurilayotgan jadval ustunlari turadi.
4. **Oraliq nusxalar (Intermediate Objects):**
   Kodingizdagi keyingi qatorga qarang: `df_filtered = df[df["amount"] > 100]`. Endi RAM'da ham eski `df` (masalan, $12 \text{ GB}$), ham yangi filtrlangan `df_filtered` (masalan, $8 \text{ GB}$) bir vaqtda turibdi! Jami $20 \text{ GB}$ RAM band bo'ldi!

### 4-qadam: CPU ma'lumotlarni qayta ishlaydi
Endi CPU RAM'dagi ma'lumotlarni kichik bo'laklarda o'zining **L3 $\rightarrow$ L2 $\rightarrow$ L1 keshlariga** tortib olib, taqqoslash (`amount > 100`), guruhlash (`groupby`) va o'rtacha qiymat (`mean`) hisoblash amallarini bajaradi.

### 5-qadam: Natija yana doimiy xotiraga saqlanadi
`summary.to_csv("summary.csv")` buyrug'i bilan tayyor kichik jadval RAM'dan olinib, doimiy xotiraga (SSD/HDD) yangi fayl sifatida yoziladi. Endi kompyuterni o'chirsangiz ham `summary.csv` saqlanib qoladi.

---

### Agar kompyuterda atigi $8 \text{ GB}$ yoki $16 \text{ GB}$ RAM bo'lsa-chi?
Yuqoridagi $5 \text{ GB}$ CSV fayl $15\text{–}20 \text{ GB}$ RAM talab qilgani uchun:
- **$8 \text{ GB}$ RAM'li kompyuterda:** Tizim darhol qattiq **swapping** ga tushib ketadi, kompyuter qotib qoladi yoki dastur `MemoryError` berib qulab tushadi.
- **Professional AI/ML muhandislari bunday vaziyatda nima qiladi?** (Kelajak uchun foydali maslahatlar):
  1. **Chunking (Bo'laklab o'qish):** Faylni birato'la emas, `pd.read_csv(..., chunksize=100_000)` orqali kichik bo'laklarda o'qib qayta ishlash.
  2. **Ma'lumot turlarini kichraytirish (Downcasting):** `float64` o'rniga `float32`, `int64` o'rniga `int32` yoki `int16`, takrorlanuvchi matnlar uchun `category` turidan foydalanish (bu RAM sarfini $2\text{–}4$ barobar kamaytiradi).
  3. **Zamonaviy formatlar va vositalar:** Og'ir CSV o'rniga siqilgan va ustunli **Parquet** formatidan, Pandas o'rniga esa tezkor va kam xotira yeydigan **Polars** yoki **DuckDB** kutubxonalaridan foydalanish.

Ko'rib turibsizki, hardware (RAM, SSD, Bandwidth) ni tushunish sizni shunchaki "kod yozuvchi" dan haqiqiy **muammolarni hal qila oladigan muhandis** darajasiga olib chiqadi!

![Bandwidth va Latency tushunchalari hamda Python'da 5 GB CSV faylni yuklash jarayoni](../images/2-lesson/4-rasm%20bandwith.jpg)

---

## 8. Takrorlash va o'zini tekshirish (Quick Review)

2-darsdagi bilimlaringizni mustahkamlash uchun quyidagi 6 ta savolga avval o'z so'zingiz bilan javob bering, keyin esa kalit javoblar bilan tekshiring.

### 1-savol: Nima uchun RAM "volatile memory" (o'zgaruvchan/uchuvchan xotira) deb ataladi?
- **O'ylab ko'rish uchun:** Kompyuter elektrdan uzilganda RAM ichidagi ma'lumotlarga nima bo'ladi?
- **Kalit javob:** RAM elektr energiyasiga bog'liq bo'lib, kompyuter o'chirilganda yoki tok uzilganda uning ichidagi barcha ma'lumotlar o'chib ketadi. Shu sababli u *volatile* (uchuvchan) xotira deyiladi.

### 2-savol: Kompyuterda yetarli RAM bo'lmaganda nima sodir bo'ladi?
- **O'ylab ko'rish uchun:** "Paging" va "Swapping" atamalarini eslang.
- **Kalit javob:** Agar dasturlar mavjud RAM'dan ko'proq xotira talab qilsa, operatsion tizim ba'zi xotira sahifalarini vaqtincha doimiy xotiraga (SSD yoki HDD) ko'chiradi — bu **paging** yoki **swapping** deyiladi. Doimiy xotira RAM'dan ancha sekin bo'lgani uchun, kuchli swapping kompyuterni keskin sekinlashtirib yuboradi (yoki xotira umuman yetmay dastur xato berib yopiladi).

### 3-savol: SSD va HDD o'rtasidagi asosiy farq nima?
- **O'ylab ko'rish uchun:** Ichki tuzilishi (mexanika vs elektronika) va tezligini solishtiring.
- **Kalit javob:** **SSD** ma'lumotlarni flash-xotira mikrosxemalarida saqlaydi va unda hech qanday harakatlanuvchi mexanik qism yo'q — shuning uchun u juda tez, jim va zarbaga chidamliroq. **HDD** esa ma'lumotlarni aylanuvchi magnit disklarda (platters) harakatlanuvchi o'qish/yozish kallagi yordamida saqlaydi — u arzonroq (har bir GB uchun), lekin ancha sekin (ayniqsa tasodifiy kirishda) va jismoniy zarbalarga sezgir.

### 4-savol: M.2 har doim NVMe deganimi?
- **O'ylab ko'rish uchun:** M.2 — bu protokolmi yoki fizik shaklmi?
- **Kalit javob:** **Yo'q.** M.2 — bu shunchaki fizik shakl va o'lcham standarti (*form factor*). M.2 uyasiga tushadigan SSD disk ham eski va sekinroq **SATA** interfeysidan, ham zamonaviy va juda tezkor **NVMe (PCIe)** protokolidan foydalanishi mumkin.

### 5-savol: Bandwidth va Latency ni oddiy so'zlar bilan tushuntiring.
- **O'ylab ko'rish uchun:** Suv quvuri yoki avtomobil yo'li o'xshatishini eslang.
- **Kalit javob:** **Bandwidth (o'tkazuvchanlik qobiliyati)** — ma'lum bir vaqt ichida (masalan, $1$ soniyada) qancha hajmdagi ma'lumotni uzatish mumkinligini bildiradi (masalan, $\text{GB/s}$). **Latency (kechikish)** — ma'lumot so'ralgan lahzadan boshlab, birinchi javob kela boshlagunicha o'tadigan kutish vaqtidir (masalan, $\text{ns}$ yoki $\text{ms}$). Tizimda bandwidth katta bo'lsa ham, latency yuqori bo'lishi mumkin.

### 6-savol: Nima uchun katta ma'lumotlar to'plami (dataset) o'zining diskdagi fayl hajmidan ko'ra ko'proq RAM talab qilishi mumkin?
- **O'ylab ko'rish uchun:** $5 \text{ GB}$ CSV fayl Pandas'da ochilganda nimalar qo'shiladi?
- **Kalit javob:** Chunki matnli fayl (masalan, CSV) RAM'ga yuklanganda u dasturlash tilining ichki obyektlariga aylantiriladi (Python obyektlari qo'shimcha xizmat ma'lumotlari — overhead talab qiladi, kichik sonlar $64$-bitli formatga kengayishi mumkin). Bundan tashqari, ma'lumotlarni filtrlash, saralash yoki o'zgartirish jarayonida RAM'da vaqtinchalik va oraliq nusxalar (intermediate objects) ham yaratiladi.

---

## 9. Amaliy kichik mashq (2-darsni mustahkamlash)

O'z kompyuteringizdagi RAM va xotira qurilmalarini hoziroq tekshirib ko'ring:

1. **Windows'da:** `Ctrl + Shift + Esc` (Task Manager) $\rightarrow$ **Performance** bo'limiga o'ting:
   - **Memory (Xotira)** ni bosing va quyidagilarni yozib oling:
     - Jami RAM hajmi ($\text{GB}$).
     - Tezligi ($\text{MT/s}$ yoki $\text{MHz}$).
     - *Slots used* (masalan, `2 of 2` bo'lsa Dual-Channel ishlayotgan bo'lishi katta ehtimol; `1 of 2` bo'lsa Single-Channel).
   - **Disk 0** (va boshqa disklar) ni bosing:
     - Disk turi **SSD** mi yoki **HDD** mi?
     - Disk modelining nomini Google'dan tekshirib, u **SATA** mi yoki **NVMe** ekanligini aniqlang.

2. **Linux / macOS terminalida:**
   - RAM hajmi va swap holatini ko'rish uchun (Linux): `free -h`
   - Disklarni ko'rish uchun (Linux): `lsblk -d -o name,rota,size,model` *(bu yerda `ROTA=0` bo'lsa SSD, `ROTA=1` bo'lsa aylanuvchi HDD!)*.

3. **Python orqali tekshirish (agar `psutil` o'rnatilgan bo'lsa):**
```python
import psutil

mem = psutil.virtual_memory()
swap = psutil.swap_memory()

print(f"Jami RAM: {mem.total / (1024**3):.2f} GB")
print(f"Band RAM: {mem.used / (1024**3):.2f} GB ({mem.percent}%)")
print(f"Jami Swap: {swap.total / (1024**3):.2f} GB (Band: {swap.percent}%)")
```

Ushbu mashqni bajarganingizdan so'ng siz kompyuteringizdagi xotira tizimini endi nafaqat nazariy, balki amaliy jihatdan ham aniq tushunib olasiz!