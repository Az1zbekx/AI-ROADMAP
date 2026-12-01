# 1-dars — Kompyuter asoslari va Markaziy Protsessor (CPU)

**Maqsad:** Kompyuter qanday ishlashini, uning asosiy fizik qismlari bir-biri bilan qanday hamkorlik qilishini va markaziy protsessor (CPU) hamda uning atrofidagi tizimlar qanday vazifalarni bajarishini chuqur, ammo sodda tilda tushunib olish.

---

## Kirish: Nima uchun AI/ML muhandisi kompyuter apparatini tushunishi kerak?

Ko'pchilik dasturlashni yoki sun'iy intellekt (AI) va mashinaviy o'qitishni (ML) o'rganishni boshlaganda shunday deb o'ylaydi: *"Men Python kodini yozsam bo'ldi, kompyuterning ichidagi temir-tersaklar bilan nima ishim bor?"*

Bu juda tabiiy fikr, lekin amaliyotda tez orada quyidagi savollarga duch kelasiz:
- Nima uchun mening Python dasturim juda sekin ishlayapti, vaholanki kompyuterim yangi?
- Nima uchun katta jadvalni (dataset) ochganimda dastur qotib qoldi yoki yopilib ketdi?
- Nima uchun protsessorda $16$ ta yadro bor deyilgan, lekin mening kodim ularning faqat bittasini ishlatyapti?
- Nima uchun noutbukim uzoq hisob-kitob qilganda qizib ketib, keyin birdan sekinlashib qolyapti?
- Kelajakda katta neyron tarmoqlarni o'qitish uchun qanday server yoki bulutli kompyuter tanlashim kerak?

Ushbu savollarning barchasiga javob topish uchun kompyuterni "qora quti" sifatida emas, balki bir-biri bilan uyg'un ishlaydigan qismlar tizimi sifatida tushunish kerak. Biz buni eng poydevordan — oddiy kompyuter qanday tuzilgani va uning markaziy protsessori qanday ishlashidan boshlaymiz. Hamma texnik raqamlarni yodlash shart emas; eng muhimi — **har bir qism nima ish qiladi, nima uchun kerak va boshqa qismlar bilan qanday bog'lanadi**, shuni anglab yetishdir.

---

## 1. Kompyuter apparat ta'minoti (Hardware) nima?

### Hardware (Apparat ta'minoti) tushunchasi

**Hardware** (apparat ta'minoti) — bu kompyuterning siz qo'lingiz bilan ushlab ko'rishingiz mumkin bo'lgan barcha fizik, moddiy qismlaridir. Agar kompyuterning korpusini ochsangiz, ichida ko'radigan mikrosxemalar, platalar, simlar, ventilyatorlar, shuningdek tashqaridagi monitor, klaviatura va sichqoncha — bularning hammasi hardware hisoblanadi.

Keling, darsimizdagi eng asosiy hardware qismlari bilan yaqindan tanishib chiqamiz va ularning har birini oddiy hayotiy misol bilan bog'laymiz:

1. **CPU (Central Processing Unit — Markaziy protsessor):**
   Kompyuterning boshqaruvchisi va asosiy hisoblovchisi. U dastur buyruqlarini o'qiydi, qaror qabul qiladi va hisob-kitoblarni bajaradi. Uni katta ofisdagi bosh menejer yoki oshxonadagi bosh oshpazga o'xshatish mumkin.

2. **RAM (Random Access Memory — Tezkor xotira):**
   Kompyuterning qisqa muddatli ishchi xotirasi. Hozir ayni damda ochiq turgan dasturlar va ishlanayotgan ma'lumotlar shu yerda saqlanadi. Uni oshpazning oldidagi **ish stoli** deb tasavvur qiling: pishirish uchun kerakli masalliqlar shu stolga qo'yiladi, chunki ularni olish juda tez va oson.

3. **Motherboard (Ona plata):**
   Barcha qismlarni bir-biriga ulaydigan asosiy elektron plata. CPU, RAM, xotira disklari, GPU va quvvat simlari — hammasi shu plataga ulanadi. Uni butun bir shaharning yo'llari va elektr tarmoqlari tizimiga yoki inson tanasidagi asab tizimiga o'xshatish mumkin.

4. **SSD (Solid State Drive) va HDD (Hard Disk Drive):**
   Kompyuterning uzoq muddatli doimiy xotirasi. Operatsion tizim, dasturlar, rasmlar, videolar va AI uchun ma'lumotlar to'plamlari (datasetlar) kompyuter o'chirilganda ham shu yerda saqlanib qoladi. Oshxona o'xshatishida bu — **katta omborxona yoki muzlatgich**. U yerda narsa ko'p, lekin har safar borib olib kelish ish stolidan olishdan ko'ra ko'proq vaqt oladi.

5. **GPU (Graphics Processing Unit — Grafik protsessor):**
   Bir vaqtning o'zida minglab sodda hisob-kitoblarni parallel (baravar) bajarishga ixtisoslashgan protsessor. Dastlab ekranda chiroyli grafika va o'yinlarni chizish uchun yaratilgan, bugungi kunda esa sun'iy intellekt va chuqur o'qitish (Deep Learning) uchun eng muhim qismga aylangan. Agar CPU bitta juda aqlli bosh oshpaz bo'lsa, GPU bir vaqtda mingta sabzini bir xil qilib to'g'ray oladigan yuzlab yordamchi ishchilarga o'xshaydi.

6. **PSU (Power Supply Unit — Quvvat bloki):**
   Devordagi rozetkadan keladigan elektr tokini kompyuter qismlari xavfsiz ishlata oladigan shaklga va kuchlanishga aylantirib beruvchi qurilma. Inson tanasida bu yurakning qon (energiya) yetkazib berishiga o'xshaydi.

7. **Cooling system (Sovutish tizimi):**
   Ishlayotgan elektron qismlar, ayniqsa CPU va GPU, juda katta issiqlik chiqaradi. Sovutish tizimi (ventilyatorlar, radiatorlar, suyuqlikli sovutgichlar) bu issiqlikni olib chiqib ketadi va qismlarning kuyib ketishi yoki sekinlashishining oldini oladi.

![Kompyuter apparat ta'minotining asosiy qismlari arxitekturasi](../images/1-lesson/lesson-01-computer-hardware-architecture.png)

---

### Software (Dasturiy ta'minot) nima?

**Software** (dasturiy ta'minot) — bu hardware'ga nima qilish kerakligini aytib turadigan dasturlar va buyruqlar majmuasidir. Siz software'ni qo'lingiz bilan ushlay olmaysiz; u mantiqiy ko'rsatmalar, kodlar va ma'lumotlar ko'rinishida xotirada yashaydi.

Software'ga misollar:
- **Operatsion tizim (OS):** Windows, Linux, macOS. Bu eng asosiy dastur bo'lib, barcha hardware resurslarini boshqaradi va boshqa dasturlarga ishlash uchun sharoit yaratadi.
- **Kundalik ilovalar:** Chrome brauzeri, Telegram, Microsoft Word, VS Code.
- **Dasturlash tillari va muhitlari:** Python interpretatori, C++ kompilyatori.
- **AI/ML kutubxonalari:** NumPy, Pandas, Scikit-learn, PyTorch, TensorFlow.

---

### Hardware va Software qanday hamkorlik qiladi?

Kompyuter faqat hardware va software birgalikda ishlagandagina foydali bo'ladi.
- **Hardware software'siz** — bu shunchaki qimmatbaho metall, kremniy va plastik bo'lagi. U elektrga ulansa ham nima qilishni bilmaydi.
- **Software hardware'siz** — bu xuddi qog'ozga yozilgan ajoyib musiqa notasi, lekin uni chaladigan cholg'u asbobi ham, sozanda ham yo'qdek gap.

**Hayotiy o'xshatish:**
Pianino va musiqachining qo'llari — bu **hardware**. Qog'ozdagi nota — bu **software**. Musiqa chiroyli chiqishi uchun ham sifatli pianino (kuchli hardware), ham to'g'ri yozilgan nota (yaxshi optimallashtirilgan software) kerak.

AI/ML sohasida bu hamkorlik ayniqsa yaqqol ko'rinadi: sizda dunyodagi eng kuchli GPU (hardware) bo'lishi mumkin, lekin agar PyTorch kutubxonasi va drayverlar (software) to'g'ri o'rnatilmagan bo'lsa, u GPU shunchaki bekor yotadi. Aksincha, eng mukammal algoritmni (software) yozsangiz ham, agar kompyuteringizning RAM va CPU quvvati (hardware) yetarli bo'lmasa, dastur juda sekin ishlaydi yoki umuman ishga tushmaydi.

---

## 2. Kompyuter dasturni ishga tushirganda ichkarida nimalar sodir bo'ladi?

Har kuni biz brauzer belgisiga ikki marta bosamiz yoki terminalda `python train.py` deb yozib `Enter` tugmasini bosamiz. Bizga bu atigi bir soniyalik oddiy harakatdek tuyuladi, ammo kompyuter ichida shu bir soniya ichida ajoyib va murakkab zanjirli jarayon ishga tushadi.

Keling, ushbu jarayonni **5 ta soddalashtirilgan bosqichda** ko'rib chiqamiz. Misol sifatida siz Python'da kichik dastur ishga tushirganingizni tasavvur qilaylik.

### 1-bosqich: Siz dasturni ishga tushirasiz
Siz sichqoncha bilan dastur belgisini bosasiz yoki klaviaturada buyruq kiritasiz. Bu signal kiritish qurilmasi (sichqoncha/klaviatura) orqali ona plataga, u yerdan esa operatsion tizimga (masalan, Windows yoki Linux'ga) yetib boradi. Operatsion tizim: *"Foydalanuvchi mana bu dasturni ishga tushirmoqchi"*, deb tushunadi.

### 2-bosqich: Operatsion tizim dastur ma'lumotlarini xotiradan (SSD/HDD) RAM'ga yuklaydi
Dastur fayllari odatda uzoq muddatli xotirada — SSD yoki HDD da saqlanadi. Lekin CPU to'g'ridan-to'g'ri SSD yoki HDD dan buyruqlarni o'qib, tez ishlata olmaydi, chunki doimiy xotira CPU tezligiga nisbatan minglab marta sekin.

Shuning uchun operatsion tizim:
1. SSD/HDD dan dasturning kerakli qismlarini topadi.
2. RAM (tezkor xotira) ichidan bo'sh joy ajratadi.
3. Dastur kodini va dastlabki ma'lumotlarni SSD/HDD dan RAM'ga nusxalaydi.

**O'xshatish:** Siz kutubxonadasiz. Kitoblar katta javonlarda (SSD/HDD) turibdi. Har safar bitta jumla o'qish uchun javonning oldiga borib-kelish juda sekin. Shuning uchun siz kerakli kitoblarni olib, oldingizdagi ish stoliga (RAM) qo'yasiz. Endi ularni varaqlash ancha tez!

### 3-bosqich: CPU buyruqlarni o'qiydi va bajaradi
Dastur RAM'ga tushgandan so'ng, operatsion tizim CPU'ga: *"Mana shu manzildan boshlab buyruqlarni bajarishni boshla"*, deydi. CPU o'zining mashhur **3 qadamli siklini** milliardlab marta takrorlay boshlaydi:
1. **Olish (Fetch):** RAM'dan (yoki keshdan) navbatdagi buyruqni olib keladi.
2. **Tushunish (Decode):** Bu buyruq nima ekanligini tahlil qiladi (masalan: "ikki sonni qo'sh", "bu qiymatni taqqosla", "xotiradan ma'lumot o'qi").
3. **Bajarish (Execute):** Buyruqni amalga oshiradi (masalan, arifmetik blok yordamida qo'shishni bajaradi).

Siz Python'da `a = 5 + 3` deb yozganingizda, aslida pastki darajada CPU uchun bu sonlarni xotiradan olish, qo'shish va natijani yana xotiraga yozish kabi bir nechta elementar mashina buyruqlariga aylanadi.

### 4-bosqich: CPU va boshqa qurilmalar kerakli ma'lumotlarni harakatlantiradi
Dastur ishlashi davomida faqat oddiy qo'shish-ayirish bo'lmaydi. Masalan:
- Agar dastur katta CSV faylni o'qishi kerak bo'lsa, CPU disk kontrolleriga buyruq beradi va fayl SSD'dan RAM'ga o'tkaziladi.
- Agar dastur neyron tarmoqni hisoblashi kerak bo'lsa, CPU kerakli matritsalarni RAM'dan GPU xotirasiga (VRAM) yuboradi va GPU'ga hisob-kitobni boshlash buyrug'ini beradi.
- Agar dastur internetdan ma'lumot yuklab olishi kerak bo'lsa, tarmoq kartasi (NIC) ishga tushadi.

### 5-bosqich: Natija ko'rsatiladi, saqlanadi yoki boshqa qurilmaga yuboriladi
Hisob-kitob tugagach, natija foydalanuvchi uchun foydali shaklga keladi:
- Ekranda (monitorda) matn, grafik yoki rasm ko'rinishida chiqariladi.
- Yangi fayl sifatida SSD/HDD ga saqlanadi (masalan, o'qitilgan AI modeli fayli).
- Yoki tarmoq orqali boshqa serverga / foydalanuvchiga yuboriladi.

### Muhim xulosa: CPU yolg'iz ishlamaydi!
Ko'pchilik yangi boshlovchilar kompyuter tezligini faqat CPU ga bog'lab qo'yadi. Aslida esa CPU butun bir orkestrning dirijyoridek: u qanchalik tezkor bo'lmasin, agar RAM yetishmasa, SSD juda sekin bo'lsa yoki ona plata ma'lumotni yetarlicha tez o'tkaza olmasa, CPU bekor kutib qoladi.

Muhandislikda bunga **bottleneck (tor bo'g'iz)** deyiladi. Tasavvur qiling, sizda soatiga $300 \text{ km}$ tezlikda yuradigan sport mashinasi (kuchli CPU) bor, lekin siz tirband, tor va chuqur ko'chada (sekin HDD yoki kam RAM) ketayapsiz. Mashinaning kuchi qancha bo'lishidan qat'i nazar, siz tirbandlik tezligida harakatlanishga majbursiz.

![Kompyuter dasturni ishga tushirganda ichkarida sodir bo'ladigan jarayonlar va bottleneck misoli](../images/1-lesson/1-rasm.jpg)

---

## 3. CPU — Markaziy Protsessor (Central Processing Unit)

Endi darsimizning markaziy qahramoni — **CPU** ni batafsil o'rganamiz.

**CPU** — bu kompyuterning asosiy **universal (general-purpose)** protsessoridir. "Universal" degan so'zga alohida e'tibor bering. Bu shuni anglatadiki, CPU faqat bitta tor vazifani emas, balki mutlaqo har xil turdagi vazifalarni bajara oladi: matn muharririda harflarni chiqarish, brauzerda veb-sahifani ochish, fayllarni arxivlash, operatsion tizimni boshqarish, ma'lumotlarni saralash, mantiqiy shartlarni (`if / else`) tekshirish va hokazo.

Uni juda bilimli, epchil va har qanday ishni eplay oladigan ustaga o'xshatish mumkin. U birin-ketin (yoki kichik guruhlar bilan) juda murakkab mantiqiy buyruqlarni katta aniqlik va tezlik bilan bajaradi.

CPU qanday ishlashini va uning texnik xususiyatlari (masalan, do'konda noutbuk tanlayotganda ko'radigan yozuvlar: *"8-Core, 16-Thread, 4.5 GHz, 16 MB L3 Cache, 45W TDP"*) nimani anglatishini bilish uchun 6 ta asosiy tushunchani yaxshilab o'zlashtirishimiz kerak.

![CPU ichki arxitekturasi: yadrolar, oqimlar, takt chastotasi, kesh, ISA va TDP](../images/1-lesson/3-rasm.jpg)

---

### 3.1. Core (Yadro) nima?

**Core (yadro)** — bu CPU chipi ichidagi mustaqil ishlov beruvchi birlikdir.

Ilgari (2000-yillarning boshigacha) deyarli barcha protsessorlar **1 yadroli (single-core)** bo'lgan. Ya'ni bitta CPU ichida faqat bitta "ishchi" bo'lgan. Agar siz bir vaqtda ham musiqa eshitib, ham brauzerda ishlab, ham fayl ko'chirmoqchi bo'lsangiz, o'sha bitta yadro vazifalar orasida juda tez (soniyasiga minglab marta) sakrab o'tib ishlagan va sizga hammasi bir vaqtda bo'layotgandek tuyulgan.

Zamonaviy protsessorlarda esa bitta chip ichiga bir nechta mustaqil yadro joylashtiriladi: 4 yadroli, 8 yadroli, 16 yadroli, serverlarda esa hatto 64, 96 yoki 128 yadroli CPU'lar mavjud.

**Hayotiy o'xshatish:**
Oshxonada 1 ta oshpaz (1 yadro) bor. Agar 4 ta buyurtma kelsa, u biridan ikkinchisiga yugurib ishlaydi. Agar oshxonaga 4 ta mustaqil oshpaz (4 yadro) qo'ysangiz, har bir oshpaz bitta taomni bir vaqtning o'zida parallel ravishda pishira oladi. Natijada umumiy ish ancha tez bitadi!

**Muhim eslatma (AI va dasturlash uchun):**
Ko'p yadro faqat **vazifa bo'linishi mumkin bo'lganda** (parallel ishlashga mos bo'lganda) katta foyda beradi. Masalan:
- Bir vaqtda Chrome, VS Code, Spotify va Docker ishlatish — ko'p yadro juda foydali.
- Katta videoni montaj qilish yoki 1000 ta rasmni oldindan qayta ishlash (data preprocessing) — ko'p yadro jarayonni bir necha barobar tezlashtiradi.
- Lekin agar siz oddiy bitta ketma-ket Python skriptini yozsangiz, u odatda faqat **1 ta yadroda** ishlaydi. Qolgan 7 ta yoki 15 ta yadro esa shunchaki tomosha qilib o'tiradi (agar maxsus `multiprocessing` kabi usullardan foydalanmasangiz).

---

### 3.2. Thread (Oqim) nima?

**Thread (oqim)** — bu CPU bajarishi uchun rejalashtirilgan buyruqlar ketma-ketligidir.

Ba'zan kompyuter xususiyatlarida shunday yozuvni ko'rasiz: **8 Cores / 16 Threads** (8 yadro / 16 oqim). Nima uchun oqimlar soni yadrolar sonidan ikki barobar ko'p?

Buning sababi **Simultaneous Multithreading (SMT)** deb ataladigan texnologiyadir (Intel buni *Hyper-Threading* deb nomlaydi).

Bu qanday ishlaydi?
Bitta fizik yadro buyruqlarni bajarayotganda ba'zan majburan kutib qoladi — masalan, RAM'dan ma'lumot kelishini kutadi. Shu kutish lahzalarida yadroning ichki hisoblash qismlari bo'sh turib qoladi. SMT texnologiyasi bitta fizik yadroga bir vaqtda **ikkita apparat oqimini (hardware thread)** boshqarish imkonini beradi. Birinchi oqim ma'lumot kutib to'xtab qolgan soniyaning milliarddan bir ulushida, yadro darhol ikkinchi oqimning ishini bajarib turadi!

**O'xshatish:**
Bitta oshpaz (1 fizik yadro) ikkita ovqatni (2 ta oqim) tayyorlayapti. Birinchi ovqat qozonda qaynashini kutib turgan paytda, u bekor turmasdan ikkinchi ovqatning sabzavotini to'g'raydi. Natijada 1 ta oshpaz 2 ta oshpazchalik kuchli bo'lmasa-da, bitta ovqatni kutib o'tirgan oshpazdan ancha samaraliroq ishlaydi (odatda $15\%$–$30\%$ gacha qo'shimcha unumdorlik beradi).

**Yadro va oqim farqini qisqacha eslab qoling:**
- **Fizik yadro (Physical Core):** Haqiqiy, alohida apparat hisoblash birligi.
- **Oqim (Thread):** Bajarilayotgan buyruqlar ketma-ketligi. Operatsion tizim SMT tufayli 1 ta yadroni 2 ta "mantiqiy protsessor" (logical CPU) sifatida ko'rishi mumkin.

---

### 3.3. Clock Speed (Takt chastotasi) nima?

CPU ichida barcha operatsiyalarni bir xil ritmda sinxronlashtirib turadigan elektron "soat" (clock) bor. **Clock speed (takt chastotasi)** — bu ushbu soatning bir soniyada necha marta "urishi" (sikl bajarishi) sonidir.

O'lchov birligi — **Gerts ($\text{Hz}$)**:
- $1 \text{ Hz}$ = soniyasiga $1$ ta sikl.
- $1 \text{ MHz}$ (Megagerts) = soniyasiga $1\,000\,000$ ($10^6$) ta sikl.
- $1 \text{ GHz}$ (Gigagerts) = soniyasiga $1\,000\,000\,000$ ($10^9$) ta sikl.

Demak, agar sizning protsessoringiz $3.5 \text{ GHz}$ chastotada ishlayotgan bo'lsa, uning elektron soati har bir soniyada $3.5 \times 10^9$ (3.5 milliard!) marta uradi. Bu aql bovar qilmaydigan tezlik!

#### Ko'p uchraydigan xato tushuncha: "GHz qancha katta bo'lsa, CPU shuncha kuchli!"
Bu eng keng tarqalgan noto'g'ri fikrlardan biridir. **Takt chastotasi umumiy unumdorlikning yagona yoki to'g'ridan-to'g'ri o'lchovi emas!**

Nima uchun?
Buni tushunish uchun ikkita avtomobil dvigatelini solishtiring:
- Eski kichik avtomobil dvigateli daqiqasiga $5000$ marta aylanishi mumkin.
- Zamonaviy kuchli sport dvigateli daqiqasiga $3500$ marta aylansa ham, birinchi mashinadan ikki barobar tezroq yuradi.

CPU'da ham xuddi shunday: muhimi faqat bir soniyada necha marta sikl bo'lishi (GHz) emas, balki **har bir siklda qancha foydali ish bajarilishi** (buni muhandislar **IPC — Instructions Per Clock** deyishadi).

Zamonaviy (masalan, 2025–2026-yilgi) $3.5 \text{ GHz}$ li protsessor 10 yil oldingi $4.5 \text{ GHz}$ li protsessordan bir necha barobar tezroq ishlaydi, chunki uning ichki arxitekturasi mukammalroq, kesh xotirasi kattaroq va har bir siklda ancha ko'p buyruqni qayta ishlay oladi. Bundan tashqari, yadrolar soni, kesh hajmi va sovutish ham umumiy tezlikka katta ta'sir qiladi.

---

### 3.4. Cache (Kesh xotira) nima va u nima uchun kerak?

Tasavvur qiling, CPU juda tez ishlaydi (soniyasiga milliardlab sikl). RAM ham ancha tez, lekin CPU'ning tezligiga nisbatan RAM baribir sekin hisoblanadi. Agar CPU har bitta kichik sonni olish uchun RAM'ga murojaat qilaversa, vaqtining katta qismini RAM'dan javob kutish bilan o'tkazib yuboradi.

Bu muammoni hal qilish uchun muhandislar CPU'ning **o'zining ichiga** (yoki unga nihoyatda yaqin joyga) juda tezkor, lekin hajmi kichik maxsus xotira — **Cache (Kesh)** o'rnatganlar.

Keshning vazifasi: CPU tez-tez ishlatadigan yoki yaqin orada kerak bo'lishi kutilayotgan ma'lumotlar va buyruqlarni qo'l ostida saqlab turish.

CPU biror ma'lumot kerak bo'lganda, avval RAM'ga emas, balki keshga qaraydi:
- Agar ma'lumot keshda topilsa (**Cache Hit**), CPU uni darhol oladi va kutish vaqti deyarli nolga teng bo'ladi.
- Agar keshda topilmasa (**Cache Miss**), CPU keyingi darajadagi keshga, oxiri esa RAM'ga murojaat qiladi.

#### CPU kesh darajalari: L1, L2 va L3

Nima uchun kesh bitta katta xotira emas, balki uchta darajaga (Level 1, Level 2, Level 3) bo'lingan? Chunki fizik qonuniyatlarga ko'ra, xotira qanchalik **tez** bo'lsa, u shunchalik **qimmat** va chip ichida ko'p joy egallaydi (ya'ni hajmi kichik bo'ladi). Shuning uchun iyerarxiya (pog'ona) yaratilgan:

| Kesh darajasi | Umumiy tushuncha | Hajmi (taxminiy) | Tezligi | Kimga tegishli? |
| :--- | :--- | :--- | :--- | :--- |
| **L1 (Level 1)** | Eng kichik va eng tez | O'nlab KB (masalan, $64 \text{ KB}$ yadro boshiga) | Eng yuqori (bir necha sikl) | Har bir yadroning shaxsiy keshi |
| **L2 (Level 2)** | L1 dan kattaroq, biroz sekinroq | Yuzlab KB – bir necha MB (masalan, $512 \text{ KB}$ – $2 \text{ MB}$) | Juda yuqori | Odatda har bir yadroga alohida (yoki juftlikka) |
| **L3 (Level 3)** | Eng katta kesh, L1/L2 dan sekinroq, lekin RAM'dan ancha tez | O'nlab MB (masalan, $16 \text{ MB}$ – $128 \text{ MB}$) | Yuqori | Odatda barcha CPU yadrolari uchun umumiy (shared) |

**Hayotiy o'xshatish (Usta va asboblar):**
Siz duradgorsiz va yog'och bilan ishlayapsiz:
- **L1 kesh** — bu qo'lingizda yoki belingizdagi kamar cho'ntagida turgan bolg'a va mix. Uni olish uchun atigi yarim soniya ketadi, lekin cho'ntagingizga ko'p narsa sig'maydi.
- **L2 kesh** — bu yoningizdagi kichik asboblar qutisi. Qo'l cho'zib olasiz, biroz ko'proq narsa sig'adi.
- **L3 kesh** — bu xonadagi umumiy asboblar shkafi. Barcha ustalar (yadrolar) undan birgalikda foydalanadi.
- **RAM** — bu qo'shni xonadagi katta ombor.
- **SSD/HDD** — bu shaharning narigi chekkasidagi ulkan baza.

Ushbu tizim tufayli CPU ko'p hollarda uzoqqa (RAM'ga) "borib o'tirmaydi", balki eng yaqin joydan ma'lumotni olib, ajoyib tezlikda ishlaydi.

![CPU ichki ishlash mexanizmi: yadrolar, kesh iyerarxiyasi va ma'lumotlar oqimi](../images/1-lesson/lesson-01-cpu-internal-architecture.png)

---

### 3.5. Instruction Set Architecture (ISA — Buyruqlar to'plami arxitekturasi)

Har bir protsessor faqat o'zi tushunadigan ma'lum bir "tilda" gaplashadi. **Instruction Set Architecture (ISA)** — bu protsessor tushuna oladigan va bajara oladigan asosiy mashina buyruqlari to'plamidir.

Bugungi kunda dunyoda ikkita eng mashhur ISA mavjud:

1. **x86-64 (yoki amd64):**
   - Asosan **Intel** va **AMD** protsessorlari tomonidan qo'llaniladi.
   - Ko'pchilik Windows noutbuklari, stol kompyuterlari (PC) va an'anaviy data-markaz serverlari shu arxitekturada ishlaydi.
   - Juda katta dasturiy ekotizimga ega va yuqori unumdorlikli vazifalarda keng qo'llaniladi.

2. **ARM (masalan, ARM64 / AArch64):**
   - Deyarli barcha smartfonlar va planshetlarda (Snapdragon, Apple A-seriyasi), shuningdek zamonaviy **Apple Silicon** (M1, M2, M3, M4) MacBook'larida va tobora ko'proq bulutli serverlarda (masalan, AWS Graviton, NVIDIA Grace CPU) ishlatiladi.
   - Asosiy ustunligi — yuqori **energiya samaradorligi** (kam elektr sarflab, yaxshi unumdorlik berish va kamroq qizish).

**Nima uchun ISA ni bilish muhim?**
Agar bir dastur (masalan, kompilyatsiya qilingan ilova yoki Docker konteyneri) `x86-64` tili uchun tayyorlangan bo'lsa, u `ARM` protsessorida to'g'ridan-to'g'ri ishlamaydi (maxsus tarjimon — emulyator kerak bo'ladi, bu esa tezlikni pasaytiradi). AI/ML dasturchilari ko'pincha o'zlarining ARM asosidagi MacBook'larida kod yozib, keyin uni x86-64 asosidagi Linux GPU serverlariga joylashtiradilar (deploy qiladilar). Shuning uchun kutubxonalar va muhitlarni tanlashda qaysi ISA bilan ishlayotganingizni bilish juda foydali.

---

### 3.6. TDP va Quvvat cheklovlari (Power Limits)

Protsessor xususiyatlarida ko'pincha **TDP** (masalan, $15 \text{ W}$, $65 \text{ W}$ yoki $125 \text{ W}$) degan ko'rsatkichni uchratasiz.

**TDP (Thermal Design Power — Issiqlik loyiha quvvati)** — bu protsessor normal/standart yuklama ostida qancha issiqlik chiqarishi kutilayotganini va sovutish tizimi qancha issiqlikni olib chiqib ketishga mo'ljallangan bo'lishi kerakligini ko'rsatuvchi raqamdir. U **Vatt ($\text{W}$)** da o'lchanadi.

#### Muhim nozik jihat: TDP har doim ham haqiqiy elektr sarfiga teng emas!
Zamonaviy protsessorlar aqlli ishlaydi:
- Agar siz shunchaki matn o'qiyotgan bo'lsangiz, $65 \text{ W}$ TDP ga ega CPU atigi $10 \text{ W}$ – $15 \text{ W}$ elektr iste'mol qilishi mumkin.
- Agar siz og'ir hisob-kitobni ishga tushirsangiz, protsessor vaqtincha yuqori tezlik rejimiga (*Turbo Boost / Precision Boost*) o'tishi va qisqa muddatga $65 \text{ W}$ dan ancha ko'p, masalan $120 \text{ W}$ – $150 \text{ W}$ gacha quvvat tortishi mumkin (agar sovutish va quvvat cheklovlari bunga ruxsat bersa).

Shuning uchun TDP — bu *"protsessor doim aynan shuncha vatt elektr yeydi"* degani emas, balki uning **issiqlik va quvvat xulq-atvorini tavsiflash hamda sovutish tizimini to'g'ri tanlash** uchun ishlatiladigan me'yoriy ko'rsatkichdir.

**Noutbuk vs Stol kompyuteri farqi:**
Yupqa ultrabuklardagi protsessorlar odatda $15 \text{ W}$ – $28 \text{ W}$ quvvat chekloviga ega bo'ladi, chunki ingichka korpusga katta sovutgich sig'maydi va batareya uzoq ishlashi kerak. Stol kompyuterlari va serverlarda esa $65 \text{ W}$ – $350 \text{ W}$ gacha bo'lgan CPU'lar ishlatiladi, chunki ularda katta sovutish tizimi va doimiy elektr tarmog'i mavjud.

---

## 4. Ona plata (Motherboard) nima?

Agar CPU — miya, RAM — ish stoli, SSD — ombor bo'lsa, ularni bir-biriga bog'lab turadigan narsa nima? Bu — **Motherboard (ona plata)**.

**Ona plata** — bu kompyuterning barcha asosiy qismlarini o'ziga birlashtiruvchi va ular o'rtasida ma'lumot hamda elektr energiyasi almashinuvini ta'minlovchi bosh elektron platadir. Agar unga yaqindan qarasangiz, yuzasi bo'ylab minglab juda ingichka mis yo'lakchalar (traces) o'tganini ko'rasiz. Ma'lumotlar elektr signallari ko'rinishida aynan shu yo'lakchalardan yorug'lik tezligiga yaqin tezlikda harakatlanadi.

### Ona plata qanday ulanishlarni ta'minlaydi?

1. **CPU Socket (Protsessor uyasi):**
   CPU o'rnatiladigan maxsus joy. Har bir protsessor oilasi o'zining maxsus soketiga ega (masalan, Intel uchun LGA 1700/1851, AMD uchun AM4/AM5). Shuning uchun xohlagan protsessorni xohlagan ona plataga qo'yib bo'lmaydi — ular bir-biriga mos (compatible) bo'lishi shart.

2. **RAM Slots (Tezkor xotira slotlari):**
   RAM modullari (plaskalari) o'rnatiladigan uzunchoq uyalar. Oddiy uy kompyuterlarida odatda 2 ta yoki 4 ta, kuchli serverlarda esa 8, 16 yoki undan ham ko'p RAM sloti bo'ladi.

3. **SSD va HDD interfeyslari:**
   - **M.2 slotlari:** Zamonaviy, juda tezkor, saqich o'ramidek kichik NVMe SSD'larni to'g'ridan-to'g'ri plataga ulash uchun.
   - **SATA portlari:** An'anaviy 2.5 dyuymli SSD va 3.5 dyuymli HDD'larni kabel orqali ulash uchun.

4. **GPU va kengaytirish slotlari (PCIe):**
   Grafik protsessor (GPU), qo'shimcha tezkor tarmoq kartalari yoki boshqa maxsus qurilmalarni ulash uchun mo'ljallangan yuqori tezlikdagi **PCIe (Peripheral Component Interconnect Express)** slotlari. AI serverlarida bir nechta GPU o'rnatish uchun bir nechta katta PCIe x16 slotlari bo'ladi.

5. **Quvvat ulagichlari (Power Connectors):**
   Quvvat blokidan (PSU) keladigan asosiy kabellar (masalan, katta 24-pin plata kabeli va CPU uchun alohida 8-pin kabel) shu yerga ulanadi va plata orqali kichik qismlarga elektr taqsimlanadi.

6. **USB, Tarmoq (Ethernet) va Audio portlari:**
   Kompyuterning tashqi dunyo bilan aloqa qilishi uchun: klaviatura, sichqoncha, fleshka, tashqi disk, internet kabeli, quloqchin va mikrofon ulanadigan portlar.

### Firmware (BIOS / UEFI) va Kontrollerlar

Ona plata shunchaki passiv simlar to'plami emas. Uning ustida maxsus mikrosxemalar mavjud:
- **Firmware (BIOS yoki zamonaviy UEFI):** Bu ona platadagi kichik doimiy xotira chipiga yozilgan eng birinchi dastur. Siz kompyuterning yoqish tugmasini bosganingizda, hali Windows yoki Linux ishga tushmasdan turib, aynan UEFI uyg'onadi. U CPU, RAM va disklarni tekshiradi (bunga *POST — Power-On Self-Test* deyiladi), ularni ishga tayyorlaydi va shundan keyingina boshqaruvni operatsion tizimga topshiradi.
- **Kontrollerlar (Chipset):** CPU hamma mayda qurilmalar (masalan, USB portlar, audio, SATA disklar) bilan o'zi bevosita ovora bo'lib qolmasligi uchun, ona platadagi maxsus **chipset** (kontrollerlar majmuasi) bu aloqalarni boshqarib, muvofiqlashtirib turadi.

![Ona plata tuzilishi, asosiy slotlari, BIOS/UEFI va chipset qismlari](../images/1-lesson/4-rasm.jpg)

---

## 5. Boshqa muhim tarkibiy qismlar

Kompyuter barqaror, xavfsiz va uzoq ishlashi uchun CPU, RAM va ona platadan tashqari yana uchta o'ta muhim tizim kerak: **Quvvat**, **Sovutish** va **Tarmoq**.

---

### 5.1. Power Supply Unit (PSU — Quvvat bloki)

Uyingizdagi devor rozetkasida odatda $220 \text{ V}$ (yoki ba'zi davlatlarda $110 \text{ V}$) **o'zgaruvchan tok (AC)** bo'ladi. Kompyuter ichidagi nozik elektron mikrosxemalar esa bunday yuqori kuchlanishga chiday olmaydi — ularga aniq, barqaror va past kuchlanishli ($+12 \text{ V}$, $+5 \text{ V}$, $+3.3 \text{ V}$) **o'zgarmas tok (DC)** kerak.

**PSU (Quvvat bloki)** aynan shu vazifani bajaradi: u rozetkadan keladigan tokni kompyuter qismlari xavfsiz iste'mol qiladigan toza o'zgarmas tokka aylantiradi va maxsus kabellar orqali ona plata, CPU, GPU hamda disklarga yetkazib beradi.

**Nima uchun PSU ni to'g'ri tanlash o'ta muhim?**
1. **Yetarli quvvat zaxirasi (Capacity):** Agar kompyuteringizda kuchli GPU (masalan, AI o'qitish uchun $350 \text{ W}$–$450 \text{ W}$ iste'mol qiladigan video karta) va kuchli CPU bo'lsa, lekin PSU atigi $400 \text{ W}$ bo'lsa, og'ir yuklama tushgan zahoti kompyuter to'satdan o'chib qoladi yoki qayta yuklanadi.
2. **To'g'ri ulagichlar (Connectors):** Zamonaviy GPU'lar va ona platalar maxsus quvvat kabellarini talab qiladi.
3. **Himoya va sifat:** Sifatli PSU elektr tarmog'ida kuchlanish sakraganda yoki qisqa tutashuv bo'lganda o'zini o'chirib, qimmatbaho CPU va GPU'ni kuyib ketishdan saqlab qoladi. Shuning uchun muhandislar hech qachon PSU dan tejab qolishni maslahat bermaydilar.

---

### 5.2. Sovutish tizimi (Cooling System)

Fizika qonuniga ko'ra (energiyaning saqlanish qonuni), elektr energiyasi milliardlab tranzistorlardan o'tib hisob-kitob bajarganda, uning katta qismi **issiqlikka** aylanadi. Ayniqsa CPU va GPU to'liq quvvatda ishlaganda kichik bir elektr plitkadek qizib ketadi.

Agar bu issiqlik doimiy ravishda olib chiqib ketilmasa, protsessor harorati bir necha soniya ichida xavfli darajaga ko'tariladi. Buning oldini olish uchun sovutish tizimi quyidagi elementlardan foydalanadi:

1. **Termopasta (Thermal Paste):**
   CPU'ning metall qopqog'i va sovutgichning asosi ko'zga silliq ko'rinsa-da, mikroskop ostida ularda mayda notekisliklar va havo bo'shliqlari bo'ladi. Havo issiqlikni yomon o'tkazadi. Termopasta shu mikroskopik bo'shliqlarni to'ldirib, issiqlikning CPU'dan radiatorga samarali o'tishini ta'minlaydi.

2. **Radiator (Heat Sink):**
   Odatda alyuminiy yoki misdan yasalgan, juda ko'p yupqa qanotchalarga ega metall bo'lagi. U issiqlikni CPU'dan o'ziga tortib oladi va katta sirt maydoni orqali atrofdagi havoga tarqatadi.

3. **Ventilyatorlar (Fans):**
   Radiator qanotchalari orasidan sovuq havoni o'tkazib, qizigan havoni kompyuter korpusidan tashqariga haydaydi.

4. **Suyuqlikli sovutish (Liquid Cooling):**
   Kuchli kompyuterlar va zamonaviy AI serverlarida havo bilan sovutish yetarli bo'lmay qolishi mumkin. Bunday tizimlarda maxsus suyuqlik nasos (pompa) yordamida naychalar bo'ylab aylanib, CPU/GPU dan issiqlikni yutib oladi va katta radiatorga olib borib sovutadi. Suyuqlik havoga qaraganda issiqlikni ancha samaraliroq tashiydi.

#### Thermal Throttling (Termal cheklanish) nima?

Tasavvur qiling, kompyuteringizning ventilyatori changga to'lib qolgan, termopastasi qurib qolgan yoki xona juda issiq. Siz katta modelni hisoblashni boshladingiz va CPU harorati xavfli chegaraga (masalan, $95^\circ\text{C}$ – $100^\circ\text{C}$ ga) yaqinlashdi.

Zamonaviy protsessorlar kuyib ketmaslik uchun o'zini himoya qilish mexanizmiga ega: ular avtomatik ravishda o'zining takt chastotasini (GHz) va kuchlanishini pasaytiradi. Bu hodisa **Thermal Throttling (termal cheklanish)** deb ataladi.

**Bu amalda qanday seziladi?**
- Dastlab dastur juda tez ishlayotgan bo'ladi, keyin 5–10 daqiqa o'tgach noutbuk qizib ketadi va ish tezligi birdan $30\%$–$50\%$ ga tushib qoladi.
- O'yinlarda kadrlar soni (FPS) keskin pasayadi.
- AI/ML vazifalarida har bir sikl (epoch) kutilganidan ancha uzoq davom eta boshlaydi.

Shuning uchun yaxshi sovutish — bu nafaqat xavfsizlik, balki **barqaror yuqori tezlik** garovidir.

---

### 5.3. Network Interface Card (NIC — Tarmoq kartasi)

**NIC (Network Interface Card)** — bu kompyuterni mahalliy tarmoqqa va internetga ulaydigan apparat qismidir. U ikki asosiy usulda ishlashi mumkin:
- **Ethernet (Simli ulanish):** Kabel orqali. Odatda barqarorroq, kechikishi (latency) kamroq va tezligi yuqoriroq.
- **Wi-Fi (Simsiz ulanish):** Radio to'lqinlar orqali. Noutbuklar va mobil qurilmalar uchun juda qulay.

Oddiy foydalanuvchi uchun tarmoq kartasi shunchaki YouTube ko'rish yoki fayl yuklab olish vositasi bo'lib tuyulishi mumkin. Ammo **serverlar va AI klasterlari** dunyosida NIC hayotiy ahamiyatga ega:
- Katta AI modellarini (masalan, GPT yoki Gemini kabi modellarni) bitta kompyuterda o'qitib bo'lmaydi. Yuzlab va minglab serverlar bir-biri bilan soniyasiga yuzlab gigabit tezlikda uzluksiz ma'lumot almashib turishi kerak.
- Agar tarmoq kartasi sekin yoki beqaror bo'lsa, dunyodagi eng qimmat GPU'lar ham bir-biridan ma'lumot kutib, bekor turib qoladi. (Biz bu mavzuni 4 va 5-darslarda yanada chuqurroq o'rganamiz).

![Quvvat bloki (PSU), sovutish tizimi va tarmoq kartasi (NIC) tuzilishi](../images/1-lesson/2-rasm.jpg)

---

## 6. Barcha qismlar birgalikda qanday hamkorlik qiladi?

Endi shu paytgacha o'rgangan barcha qismlarimizni bitta umumiy rasmga birlashtiramiz. Quyidagi soddalashtirilgan kontseptual diagrammaga diqqat bilan qarang:

```text
             User / Program
                   |
             Operating System
                   |
                  CPU
              /    |    \
           RAM   Cache  GPU
            |             |
       SSD / HDD       GPU Memory
```

*(Eslatma: Bu o'rganish uchun soddalashtirilgan sxema. Haqiqiy kompyuterlarda ona plata, PCIe shinalari, xotira kontrollerlari va boshqa qo'shimcha bog'lovchi mikrosxemalar ham ishtirok etadi).*

Keling, ushbu diagramma qanday "jonlanishini" bitta konkret hayotiy misolda ko'rib chiqamiz.

### Misol: Siz kompyuterda Python orqali rasmni ochib, unga AI filtri qo'llayapsiz

1. **User / Program (Foydalanuvchi / Dastur):**
   Siz dasturingizni ishga tushirasiz va `rasm.jpg` faylini qayta ishlash buyrug'ini berasiz.

2. **Operating System (Operatsion tizim):**
   Windows yoki Linux bu so'rovni qabul qiladi. U dasturga ruxsat beradi va qaysi resurslarni (RAM, CPU, disk) ajratishni boshqaradi.

3. **SSD / HDD $\rightarrow$ RAM:**
   `rasm.jpg` fayli va Python dasturining o'zi doimiy xotirada (SSD/HDD) turgan edi. Operatsion tizim ularni tezkor xotiraga — **RAM** ga yuklaydi.

4. **RAM $\leftrightarrow$ Cache $\leftrightarrow$ CPU:**
   **CPU** dastur buyruqlarini RAM'dan o'qishni boshlaydi. Tez-tez kerak bo'ladigan kichik ma'lumotlarni o'zining ichidagi **Cache (L1/L2/L3)** ga joylashtirib, juda tez qayta ishlaydi. CPU rasmni ochadi, o'lchamini tekshiradi va neyron tarmoq uchun tayyorlaydi.

5. **CPU $\rightarrow$ GPU va GPU Memory (VRAM):**
   Endi rasmga murakkab AI filtrini qo'llash (millionlab piksellar ustida matritsa amallari bajarish) vaqti keldi. CPU bu og'ir parallel ishni o'zi bajarib o'tirmasdan, rasm ma'lumotlarini **GPU Memory (VRAM)** ga yuboradi va **GPU** ga buyruq beradi.

6. **GPU hisob-kitobi va natijani qaytarish:**
   GPU o'zining xotirasidagi ma'lumotlar ustida minglab parallel hisob-kitoblarni bir lahzada bajaradi. Tayyor natija yana RAM/CPU orqali ekranga chiqariladi yoki yangi fayl sifatida **SSD/HDD** ga saqlanadi.

7. **Orqa fondagi "ko'rinmas qahramonlar":**
   Bu butun jarayon davomida:
   - **Motherboard** barcha ma'lumotlarni bir qismdan ikkinchisiga tashib turadi.
   - **PSU** hammaga barqaror elektr energiyasi yetkazib beradi.
   - **Cooling System** CPU va GPU qizib ketib sekinlashib qolmasligi uchun issiqlikni haydab turadi.
   - Agar natijani bulutga yuklasangiz, **NIC** uni internetga uzatadi.

Mana shu butun tizimning uyg'un ishlashi tufayli siz ekranda atigi bir necha soniyada tayyor natijani ko'rasiz!

---

## 7. Takrorlash va o'zini tekshirish (Quick Review)

1-darsni haqiqatan ham o'zlashtirganingizga ishonch hosil qilish uchun quyidagi 6 ta savolga **avval matnga qaramasdan, o'z so'zingiz bilan** javob berib ko'ring. So'ngra pastdagi qisqa kalit javoblar bilan solishtiring.

### 1-savol: Hardware va Software o'rtasidagi farq nima?
- **O'ylab ko'rish uchun:** Qo'l bilan ushlab bo'ladigan va ushlab bo'lmaydigan narsalar qaysilar?
- **Kalit javob:** **Hardware** — kompyuterning fizik, moddiy qismlari (CPU, RAM, ona plata, SSD, GPU, PSU va b.). **Software** — bu hardware'ga nima qilish kerakligini aytib turadigan dasturlar va buyruqlar majmuasi (OS, brauzer, Python, AI kutubxonalari). Kompyuter ular birgalikda ishlagandagina vazifa bajaradi.

### 2-savol: CPU nima uchun javobgar?
- **O'ylab ko'rish uchun:** Uni nima uchun "universal" protsessor deyishadi?
- **Kalit javob:** CPU kompyuterning asosiy universal protsessori bo'lib, u dastur buyruqlarini o'qish, tahlil qilish, bajarish hamda kompyuterdagi ko'plab operatsiyalar va boshqa qurilmalar ishini muvofiqlashtirish uchun javobgardir.

### 3-savol: CPU yadrosi (Core) va oqimi (Thread) o'rtasidagi farq nima?
- **O'ylab ko'rish uchun:** Fizik qism qaysi, buyruqlar ketma-ketligi qaysi?
- **Kalit javob:** **Core (yadro)** — bu CPU ichidagi mustaqil fizik ishlov beruvchi birlik. **Thread (oqim)** — bajarish uchun rejalashtirilgan buyruqlar ketma-ketligi. SMT (Simultaneous Multithreading) texnologiyasiga ega CPU'larda bitta fizik yadro kutish vaqtlaridan unumli foydalanib, bir vaqtda ikkita apparat oqimini boshqara oladi.

### 4-savol: Nima uchun CPU'da kesh (Cache) xotira bor?
- **O'ylab ko'rish uchun:** RAM bo'la turib, kesh nega kerak bo'ldi?
- **Kalit javob:** CPU juda tez ishlaydi, RAM esa unga nisbatan sekinroq. Kesh — bu CPU'ning o'zida (yoki unga juda yaqin) joylashgan kichik, lekin nihoyatda tezkor xotira. U tez-tez kerak bo'ladigan ma'lumotlarni protsessorga yaqin ushlab turadi va CPU'ning RAM'dan ma'lumot kutib vaqt yo'qotishini kamaytiradi.

### 5-savol: Ona plata (Motherboard) nimalarni ulaydi?
- **O'ylab ko'rish uchun:** Kompyuter ichidagi barcha qismlar qayerga borib tutashadi?
- **Kalit javob:** Ona plata CPU (soket orqali), RAM (slotlar orqali), SSD va HDD (M.2/SATA orqali), GPU va kengaytirish kartalari (PCIe orqali), quvvat bloki (quvvat ulagichlari orqali) hamda tashqi qurilmalarni (USB, tarmoq, audio portlari orqali) bir-biriga ulaydi va firmware/kontrollerlar yordamida ularning ishini muvofiqlashtiradi.

### 6-savol: CPU haddan tashqari qizib ketsa nima sodir bo'lishi mumkin?
- **O'ylab ko'rish uchun:** "Thermal throttling" atamasini eslang.
- **Kalit javob:** Agar CPU juda qizib ketsa, u o'zini shikastlanishdan va kuyib ketishdan himoya qilish uchun avtomatik ravishda o'z tezligini (takt chastotasini) pasaytiradi. Bu **thermal throttling** deb ataladi va kompyuterning sezilarli darajada sekinlashishiga olib keladi. Agar harorat undan ham oshib ketsa, kompyuter favqulodda o'chib qolishi mumkin.

---

## Amaliy kichik mashq (1-darsni mustahkamlash)

O'qiganlaringizni real hayot bilan bog'lash uchun hozir o'zingizning kompyuteringizni tekshirib ko'ring:
- **Windows'da:** `Ctrl + Shift + Esc` tugmalarini bosing $\rightarrow$ **Performance (Unumdorlik)** bo'limiga o'ting $\rightarrow$ **CPU** ni tanlang.
- **macOS'da:** Yuqori chap burchakdagi Apple belgisi $\rightarrow$ *About This Mac* (yoki *Activity Monitor*).
- **Linux'da:** Terminalda `lscpu` buyrug'ini yozing.

O'z kompyuteringiz haqida quyidagi 4 ta ma'lumotni daftaringizga yozib oling:
1. CPU modeli (masalan, Intel Core i5 / AMD Ryzen 7 / Apple M2) va uning arxitekturasi (x86-64 yoki ARM).
2. Fizik yadrolar (Cores) soni.
3. Mantiqiy protsessorlar / oqimlar (Logical processors / Threads) soni.
4. L1, L2 va L3 kesh xotira hajmlari (agar ko'rsatilgan bo'lsa).

Bu mashq nazariy bilimlaringizni darhol amaliyotga aylantiradi!