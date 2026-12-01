# Simple Linear Regression: Mukammal Nazariy va Amaliy Darslik

Mashinali o‘rganish (Machine Learning) sohasida uzluksiz sonli qiymatlarni bashorat qilish masalasi **regressiya** deb ataladi. Ushbu darslik oddiy chiziqli regressiya (Simple Linear Regression) mavzusini uning eng tub poydevoridan — analitik matematik keltirib chiqarilishidan tortib, matritsalar algebrasi, hisoblash murakkabligi hamda amaliy muhandislik shartlarigacha bo‘lgan barcha jabhalarini tizimli va ravon tushuntirib beradi.

---

## 1. Kirish va Geometrik Intuitsiya

Oddiy chiziqli regressiya — bu bitta kiruvchi omil ($X$, mustaqil o‘zgaruvchi yoki belgi/feature) va unga bog‘liq bo‘lgan bitta chiquvchi natija ($Y$, bog‘liq o‘zgaruvchi yoki target) o‘rtasidagi to‘g‘ri chiziqli qonuniyatni topish modelidir.

Masalan, mamlakatda aholi jon boshiga to‘g‘ri keladigan yalpi ichki mahsulot (YaIM / GDP per capita) oshgani sari, fuqarolarning hayotdan qoniqish darajasi (Life satisfaction) ham to‘g‘ri chiziqli ravishda o‘sib borishi kuzatiladi. Agar kuzatuvlarimizni ikki o‘lchamli tekislikda nuqtalar sifatida tasvirlasak, real hayotdagi shovqinlar (noise) tufayli nuqtalar bir to‘g‘ri chiziqda yotmaydi, balki tarqoq "bulut" hosil qiladi.

Chiziqli regressiya algoritmining tub maqsadi — **ushbu sochilgan nuqtalar bulutining mutlaq markazidan shunday yagona to‘g‘ri chiziq o‘tkazishki, u barcha nuqtalarga imkon qadar eng yaqin bo‘lsin**. Ushbu chiziq xalqaro ilmiy adabiyotda **"Line of Best-Fit" (Eng mos keluvchi chiziq)** deb yuritiladi.

---

## 2. Matematik Modelning Formulalanishi

Maktab geometriyasidan ma’lumki, tekislikdagi har qanday to‘g‘ri chiziq $y = kx + b$ ko‘rinishida ifodalanadi. Mashinali o‘rganish va statistikada ushbu ifoda quyidagi ikki asosiy tenglama orqali yoziladi.

### A. Haqiqiy Kuzatuv Tenglamasi (Actual Observation)
Har bir $i$-kuzatuv uchun real hayotdagi qiymat:

$$y_i = a + b \cdot x_i + \varepsilon_i$$

### B. Model Bashorati Tenglamasi (Predicted Value)
Modelimiz to‘g‘ri chiziq bo‘yicha hisoblaydigan nazariy bashorat:

$$\hat{y}_i = a + b \cdot x_i$$

Ushbu formulalardagi har bir o‘zgaruvchi va parametrning aniq ma’nosi quyidagicha:
* $y_i$ — $i$-kuzatuvdagi **haqiqiy qiymat** (Target). Masalan, uyning haqiqiy bozor narxi.
* $\hat{y}_i$ ("y-hat" deb o‘qiladi) — modelimiz to‘g‘ri chiziq asosida bashorat qilgan **taxminiy qiymat**.
* $x_i$ — $i$-kuzatuvdagi kiruvchi ma’lumot (**Mustaqil o‘zgaruvchi / Feature**). Masalan, uyning maydoni.
* $a$ (ko‘pincha $\beta_0$ yoki $\theta_0$ deb belgilanadi) — **Intercept (Erkin had / Kesishish nuqtasi / Bias)**. Bu to‘g‘ri chiziqning vertikal $Y$ o‘qini kesib o‘tish nuqtasidir. Ya’ni, agar kiruvchi xususiyat $x = 0$ bo‘lsa, model bashorat qiladigan boshlang‘ich bazaviy qiymat $a$ ga teng bo‘ladi.
* $b$ (ko‘pincha $\beta_1$ yoki $\theta_1$ deb belgilanadi) — **Slope (Burchak koeffitsiyenti / Qiyalik / Weight)**. Modelning sezgirligi va yo‘nalishini belgilaydi. U $X$ o‘zgaruvchisi 1 birlikka oshganda, $Y$ o‘rtacha qancha miqdorga o‘zgarishini bildiradi.
* $\varepsilon_i$ (yoki $e_i$) — **Residual (Qoldiq xatolik / Error term)**. Haqiqiy qiymat bilan model bashorati o‘rtasidagi vertikal masofa, ya’ni adashish miqdori:

$$e_i = y_i - \hat{y}_i = y_i - (a + b \cdot x_i)$$

---

## 3. Optimizatsiya Maqsadi: Xatolik Funksiyasi (Cost Function)

Kompyuter o‘tkazgan chiziq qanchalik sifatli ekanligini ob’yektiv baholashi uchun unga xatoliklarni o‘lchovchi mezon — **Cost Function (Xarajat funksiyasi)** berilishi lozim.

Oddiy chiziqli regressiyada barcha kuzatuvlar bo‘yicha qoldiq xatolar kvadratlarining yig‘indisi — **Sum of Squared Errors (SSE)** yoki **Residual Sum of Squares (RSS)** minimallashtiriladi:

$$f(a, b) = \sum_{i=1}^n e_i^2 = \sum_{i=1}^n (y_i - \hat{y}_i)^2 = \sum_{i=1}^n \big(y_i - (a + b \cdot x_i)\big)^2$$

### Nima Uchun Aynan Xatolar Kvadrati Olinadi?
1. **Manfiylikni yo‘qotish:** Ayrim nuqtalar chiziqdan yuqorida (musbat xato), ayrimlari pastda (manfiy xato) joylashadi. Agar oddiy xatolar to‘g‘ridan-to‘g‘ri yig‘ilsa, ular bir-birini qisqartirib yuboradi va soxta nol beradi. Kvadratga ko‘tarish barcha xatoliklarni musbat qiladi.
2. **Katta xatolarni keskin jazolash:** Kvadrat funksiya kichik adashishlarga (masalan, 2 birlik xato $2^2 = 4$) nisbatan yirik adashishlarni (masalan, 10 birlik xato $10^2 = 100$) nomutanosib ravishda og‘ir jazolaydi. Bu modelni yirik xatoliklardan qochishga majbur qiladi.
3. **Matematik qulaylik va qabariqlik (Convexity):** Kvadratik funksiya silliq, uzluksiz va qabariqdir. Uning grafigi ko‘p o‘lchamli fazoda bitta "kosaga" (paraboloidga) o‘xshaydi. Bu shuni anglatadiki, funksiyada hech qanday chalg‘ituvchi lokal minimumlar bo‘lmaydi — faqat bitta mutlaq global minimum mavjud bo‘lib, uning hosilasini nolga tenglashtirib analitik yechimni topish mumkin.

Ushbu SSE funksiyasini minimallashtirish usuli fanda **Ordinary Least Squares (OLS — Eng kichik kvadratlar usuli)** deb ataladi.

---

## 4. Qadamma-Qadam Matematik Chiqarilish (Analytical Derivation)

Bizning maqsadimiz — $f(a, b)$ xarajat funksiyasini eng kichik qiymatga keltiradigan $a$ va $b$ parametrlarini topish. Matematik analiz qoidalariga binoan, silliq funksiyaning ekstremum (minimum) nuqtasida uning har bir noma’lum parametr bo‘yicha olingan **xususiy hosilalari (partial derivatives) qat’iy nolga teng bo‘lishi shart**:

$$\begin{cases} \dfrac{\partial f(a, b)}{\partial a} = 0 \\[2ex] \dfrac{\partial f(a, b)}{\partial b} = 0 \end{cases}$$

Quyida har bir hosilaning olinishi va algebraik soddalashtirilishini bosqichma-bosqich ko‘rib chiqamiz.

### 1-qadam: $a$ parametri bo‘yicha xususiy hosila olish
Murakkab funksiyani differensiallashning zanjir qoidasini (chain rule) qo‘llaymiz:

$$\frac{\partial f}{\partial a} = \sum_{i=1}^n \frac{\partial}{\partial a} \big(y_i - a - b \cdot x_i\big)^2$$

Tashqi daraja qoidasi bo‘yicha $2$ darajasi oldinga tushadi va ichki ifodaning $a$ bo‘yicha hosilasiga ko‘paytiriladi:

$$\frac{\partial f}{\partial a} = \sum_{i=1}^n 2\big(y_i - a - b \cdot x_i\big) \cdot \frac{\partial}{\partial a}\big(y_i - a - b \cdot x_i\big)$$

Ichki qismda faqat $-a$ hadi $a$ ga bog‘liq, qolgan barcha hadlar konstanta deb qaraladi. Demak, $\frac{\partial}{\partial a}(y_i - a - b x_i) = -1$. Natijada:

$$-2 \sum_{i=1}^n \big(y_i - a - b \cdot x_i\big) = 0$$

Tenglamaning ikkala tomonini $-2$ ga bo‘lib yuboramiz:

$$\sum_{i=1}^n \big(y_i - a - b \cdot x_i\big) = 0$$

Yig‘indi belgisini har bir hadga alohida taqsimlaymiz:

$$\sum_{i=1}^n y_i - \sum_{i=1}^n a - b \sum_{i=1}^n x_i = 0$$

Bu yerda $\sum_{i=1}^n a$ ifodasi $a$ konstantasining $n$ marotaba o‘z-o‘ziga qo‘shilishini bildiradi, ya’ni $\sum_{i=1}^n a = n \cdot a$. Shunday qilib, **1-asosiy normal tenglamamiz** hosil bo‘ladi:

$$\sum_{i=1}^n y_i = n \cdot a + b \sum_{i=1}^n x_i$$

---

### 2-qadam: $b$ parametri bo‘yicha xususiy hosila olish
Endi xuddi shu zanjir qoidasini $b$ parametri bo‘yicha qo‘llaymiz:

$$\frac{\partial f}{\partial b} = \sum_{i=1}^n 2\big(y_i - a - b \cdot x_i\big) \cdot \frac{\partial}{\partial b}\big(y_i - a - b \cdot x_i\big)$$

Ichki qismning $b$ bo‘yicha hosilasi $-x_i$ ga teng bo‘ladi. Shuning uchun:

$$-2 \sum_{i=1}^n x_i \big(y_i - a - b \cdot x_i\big) = 0$$

Tenglamani $-2$ ga bo‘lib, qavs ichiga $x_i$ ni ko‘paytirib chiqamiz:

$$\sum_{i=1}^n \big(x_i y_i - a x_i - b x_i^2\big) = 0$$

Yig‘indilarni alohida ajratib yozamiz:

$$\sum_{i=1}^n x_i y_i - a \sum_{i=1}^n x_i - b \sum_{i=1}^n x_i^2 = 0$$

Manfiy hadlarni o‘ng tomonga o‘tkazsak, **2-asosiy normal tenglamamiz** kelib chiqadi:

$$\sum_{i=1}^n x_i y_i = a \sum_{i=1}^n x_i + b \sum_{i=1}^n x_i^2$$

---

### 3-qadam: O‘rtacha qiymatlar (Mean Form) orqali yozish
Hosil bo‘lgan ikkita normal tenglamani birgalikda tizim holatida yozamiz:

$$\begin{cases} \sum y_i = n \cdot a + b \sum x_i \\[1.5ex] \sum x_i y_i = a \sum x_i + b \sum x_i^2 \end{cases}$$

Ushbu tenglamalarning har bir hadini kuzatuvlar soni $n$ ga bo‘lib yuboramiz. Arifmetik o‘rtacha qiymatlar ta’rifiga ko‘ra:
* $\bar{y} = \frac{\sum y_i}{n}$ — $Y$ ning o‘rtacha qiymati.
* $\bar{x} = \frac{\sum x_i}{n}$ — $X$ ning o‘rtacha qiymati.
* $\overline{xy} = \frac{\sum x_i y_i}{n}$ — $X$ va $Y$ ko‘paytmasining o‘rtachasi.
* $\overline{x^2} = \frac{\sum x_i^2}{n}$ — $X^2$ ning o‘rtacha qiymati.

Birinchi tenglamani $n$ ga bo‘lsak:

$$\frac{\sum y_i}{n} = a + b \frac{\sum x_i}{n} \implies \bar{y} = a + b \bar{x}$$

Ushbu ifodadan erkin had $a$ ning ochiq formulasini olamiz:

$$a = \bar{y} - b \bar{x}$$

Bu natija juda muhim geometrik qonuniyatni ochib beradi: **Eng optimal regressiya to‘g‘ri chizig‘i doimo ma’lumotlarning markaziy nuqtasi hisoblangan $(\bar{x}, \bar{y})$ koordinatasidan aniq o‘tadi.**

Ikkinchi tenglamani $n$ ga bo‘lsak:

$$\overline{xy} = a \bar{x} + b \overline{x^2}$$

Endi topilgan $a = \bar{y} - b \bar{x}$ ifodasini ikkinchi tenglamaga qo‘yamiz:

$$\overline{xy} = (\bar{y} - b \bar{x})\bar{x} + b \overline{x^2}$$

$$\overline{xy} = \bar{y}\bar{x} - b (\bar{x})^2 + b \overline{x^2}$$

$b$ qatnashgan hadlarni birlashtiramiz:

$$\overline{xy} - \bar{x}\bar{y} = b \big(\overline{x^2} - (\bar{x})^2\big)$$

Bu yerdan burchak koeffitsiyenti $b$ ning analitik yechimini ajratib olamiz:

$$b = \frac{\overline{xy} - \bar{x}\bar{y}}{\overline{x^2} - (\bar{x})^2}$$

Agar buni asl yig‘indilar ko‘rinishiga qaytarsak, statistikadagi mashhur kovariatsiya va dispersiya nisbati formulasi kelib chiqadi:

$$b = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^n (x_i - \bar{x})^2} = \frac{\text{Cov}(X, Y)}{\text{Var}(X)}$$

---

## 5. Matritsalar Algebrasi va 2x2 Matritsa Yechimi

Chiziqli algebra usullari ushbu tenglamalar tizimini dasturlashda va kompyuter hisoblashlarida eng ixcham va qulay shaklga keltiradi.

### A. Matritsalarni Ko‘paytirish Qoidasi
Ikkita matritsani o‘zaro ko‘paytirish ($A \times B$) uchun birinchi matritsaning **ustunlar soni** ikkinchi matritsaning **qatorlar soniga** teng bo‘lishi shart:
* Agar $A$ matritsaning o‘lchami $m \times n$ ($m$ ta qator, $n$ ta ustun) bo‘lsa,
* $B$ matritsaning o‘lchami $n \times p$ ($n$ ta qator, $p$ ta ustun) bo‘lishi lozim.
* Natijaviy $C = A \cdot B$ matritsaning o‘lchami $m \times p$ bo‘ladi.

### B. 2x2 Matritsa Tizimini Tuzish va Teskarilash
O‘rtacha qiymatlar orqali ifodalangan tenglamalar sistemamiz:

$$\begin{cases} 1 \cdot a + \bar{x} \cdot b = \bar{y} \\[1.5ex] \bar{x} \cdot a + \overline{x^2} \cdot b = \overline{xy} \end{cases}$$

Ushbu tizimni matritsaviy ko‘rinishda yozamiz:

$$\begin{pmatrix} 1 & \bar{x} \\ \bar{x} & \overline{x^2} \end{pmatrix} \begin{pmatrix} a \\ b \end{pmatrix} = \begin{pmatrix} \bar{y} \\ \overline{xy} \end{pmatrix}$$

Noma’lum parametrlar vektori $\begin{pmatrix} a \\ b \end{pmatrix}$ ni topish uchun tenglamaning ikkala tomonini chap tomondan koeffitsiyentlar matritsasining **teskari matritsasiga (inverse matrix)** ko‘paytiramiz:

$$\begin{pmatrix} a \\ b \end{pmatrix} = \begin{pmatrix} 1 & \bar{x} \\ \bar{x} & \overline{x^2} \end{pmatrix}^{-1} \begin{pmatrix} \bar{y} \\ \overline{xy} \end{pmatrix}$$

Ma’lumki, $2 \times 2$ o‘lchamli $M = \begin{pmatrix} p & q \\ r & s \end{pmatrix}$ matritsaning teskarisi quyidagi formula orqali hisoblanadi:

$$M^{-1} = \frac{1}{\det(M)} \begin{pmatrix} s & -q \\ -r & p \end{pmatrix} = \frac{1}{ps - qr} \begin{pmatrix} s & -q \\ -r & p \end{pmatrix}$$

Bizning koeffitsiyentlar matritsamiz uchun determinant:

$$\det = 1 \cdot \overline{x^2} - \bar{x} \cdot \bar{x} = \overline{x^2} - (\bar{x})^2$$

Demak, teskari matritsa:

$$\begin{pmatrix} 1 & \bar{x} \\ \bar{x} & \overline{x^2} \end{pmatrix}^{-1} = \frac{1}{\overline{x^2} - (\bar{x})^2} \begin{pmatrix} \overline{x^2} & -\bar{x} \\ -\bar{x} & 1 \end{pmatrix}$$

Endi parametrlar vektorini topamiz:

$$\begin{pmatrix} a \\ b \end{pmatrix} = \frac{1}{\overline{x^2} - (\bar{x})^2} \begin{pmatrix} \overline{x^2} & -\bar{x} \\ -\bar{x} & 1 \end{pmatrix} \begin{pmatrix} \bar{y} \\ \overline{xy} \end{pmatrix} = \frac{1}{\overline{x^2} - (\bar{x})^2} \begin{pmatrix} \overline{x^2}\bar{y} - \bar{x}\overline{xy} \\ -\bar{x}\bar{y} + 1 \cdot \overline{xy} \end{pmatrix}$$

E’tibor bering, pastki qatordagi natija:

$$b = \frac{\overline{xy} - \bar{x}\bar{y}}{\overline{x^2} - (\bar{x})^2}$$

Bu oldingi bo‘limda xususiy hosilalar orqali topilgan analitik natija bilan aynan bir xil. Matritsa usuli ushbu tenglamani ixcham va yagona qadamda ifodalash imkonini berdi.

---

## 6. Umumiy Normal Tenglama (Normal Equation)

Yuqoridagi 2D holatni ixtiyoriy sondagi ustunlar (va bitta $X$ uchun ham) umumlashtirish uchun **dizayn matritsasi** $\mathbf{X}$ tushunchasi kiritiladi.

Agar bizda $m$ ta kuzatuv va bitta $X$ o‘zgaruvchisi bo‘lsa, erkin had $a$ ko‘payishi uchun matritsaning birinchi ustuniga faqat $1$ lardan iborat soxta ustun (*dummy feature*, $x_0 = 1$) qo‘shiladi:

$$\mathbf{X} = \begin{pmatrix} 1 & x_1 \\ 1 & x_2 \\ \vdots & \vdots \\ 1 & x_m \end{pmatrix}, \quad \boldsymbol{\beta} = \begin{pmatrix} a \\ b \end{pmatrix}, \quad \mathbf{y} = \begin{pmatrix} y_1 \\ y_2 \\ \vdots \\ y_m \end{pmatrix}$$

Barcha kuzatuvlar bo‘yicha model bashorati matritsalar ko‘paytmasi orqali ifodalanadi:

$$\hat{\mathbf{y}} = \mathbf{X} \boldsymbol{\beta}$$

Barcha nuqtalar bo‘yicha xatoliklar kvadrati yig‘indisini matritsa ko‘rinishida minimallashtirsak:

$$f(\boldsymbol{\beta}) = (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^T (\mathbf{y} - \mathbf{X}\boldsymbol{\beta}) \to \min$$

Ushbu ifodadan $\boldsymbol{\beta}$ bo‘yicha matritsaviy hosila olib, nolga tenglashtirilsa, quyidagi mashhur **Normal Tenglama (Normal Equation)** kelib chiqadi:

$$\mathbf{X}^T \mathbf{X} \boldsymbol{\beta} = \mathbf{X}^T \mathbf{y}$$

Ikkala tomonni chapdan $(\mathbf{X}^T \mathbf{X})^{-1}$ ga ko‘paytirib, yakuniy analitik yechimni topamiz:

$$\boldsymbol{\beta} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$

### Hisoblash Murakkabligi va SVD Usuli (Hands-On ML Tahlili)
Normal Equation bir qarashda mukammal va bir urinishda to‘g‘ri javob beradigan formuladek ko‘rinadi. Biroq amaliyotda uning o‘ziga xos hisoblash cheklovlari mavjud:

1. **Vaqt murakkabligi (Computational Complexity):** $(\mathbf{X}^T \mathbf{X})$ matritsasining o‘lchami $(n+1) \times (n+1)$ bo‘ladi (bu yerda $n$ — belgilar/features soni). Bunday matritsaning teskarisini hisoblash algoritmlarining murakkabligi taxminan $\mathcal{O}(n^{2.4})$ dan $\mathcal{O}(n^3)$ gacha boradi. Bu shuni anglatadiki, agar ustunlar soni 2 barobar oshsa, hisoblash vaqti $2^3 = 8$ barobarga uzayadi. Agar ustunlar soni 100,000 taga yetsa, Normal Equation kompyuter xotirasini to‘ldirib yuboradi (Out of Memory).
2. **Singulyarlik (Non-invertible matrix) xavfi:** Agar ma’lumotlar soni ustunlar sonidan kam bo‘lsa ($m < n$) yoki ustunlar o‘rtasida to‘liq chiziqli bog‘liqlik (redundant features) mavjud bo‘lsa, $(\mathbf{X}^T \mathbf{X})$ matritsasining determinanti 0 ga teng bo‘lib qoladi va uning teskarisini hisoblab bo‘lmaydi.
3. **Scikit-Learn va SVD yechimi:** Scikit-Learn kutubxonasidagi `LinearRegression` klassi ichki arxitekturada to‘g‘ridan-to‘g‘ri oddiy teskari matritsani hisoblamaydi. U **SVD (Singular Value Decomposition)** faktorizatsiyasidan foydalanib, **Mur-Penrouz psevdo-teskari matritsasini** ($\mathbf{X}^+$) hisoblaydi:

$$\boldsymbol{\beta} = \mathbf{X}^+ \mathbf{y}$$

Bu usul taxminan $\mathcal{O}(n^2)$ vaqtda ishlaydi va matritsa determinantga ega bo‘lmagan hollarda ham barqaror yagona yechimni topa oladi.

4. **Gradient Descent (GD) bilan taqqoslash:** Ma’lumotlar o‘ta yirik (millionlab qatorlar yoki yuz minglab ustunlar) bo‘lganda, yopiq analitik formulalar o‘rniga **Gradient Descent** iterativ optimizatsiya algoritmi ishlatiladi. U parametrlar qiymatini xarajat funksiyasining manfiy gradienti yo‘nalishida bosqichma-bosqich yangilab boradi:

$$\boldsymbol{\theta}^{(\text{next})} = \boldsymbol{\theta} - \eta \nabla_{\boldsymbol{\theta}} \text{MSE}(\boldsymbol{\theta})$$

| Xususiyati | Normal Equation | SVD ($\mathbf{X}^+$) | Batch Gradient Descent |
| :--- | :--- | :--- | :--- |
| **Katta $m$ (qatorlar soni)** | Tez ($\mathcal{O}(m)$) | Tez ($\mathcal{O}(m)$) | Sekin (katta ma'lumotda) |
| **Katta $n$ (ustunlar soni)** | Juda sekin ($\mathcal{O}(n^3)$) | Sekin ($\mathcal{O}(n^2)$) | Juda tez ($\mathcal{O}(n)$) |
| **Giperparametrlar** | Yo‘q (0 ta) | Yo‘q (0 ta) | Bor (Learning rate $\eta$, epoxalar) |
| **Xususiyatlarni masshtablash** | Shart emas | Shart emas | **Qat’iy shart** |

---

## 7. 1-Kitob Qo‘shimchasi: Chiziqli Regressiyaning 5 Oltin Sharti (Assumptions)

Nazariy formulalar qanchalik go‘zal bo‘lmasin, amaliy mashinali o‘rganishda model sifatli ishlashi uchun ma’lumotlar quyidagi **5 ta klassik statistik shartga (Assumptions)** javob berishi shart. Agar ma’lumotlar ushbu talablarni buzsa, Python hech qanday xato bermasdan kodni bajaradi, biroq model chiqargan bashoratlar biznes uchun soxta va xavfli bo‘lib qoladi.

> **Regressiyaning 5 Asosiy Talabi:**
> 1. **Linearity (Chiziqlilik):** Kiruvchi omil va nishon o‘rtasida to‘g‘ri chiziqli bog‘liqlik.
> 2. **Independence of Errors (Xatoliklarning mustaqilligi):** Qoldiqlar orasida avtokorrelyatsiya bo‘lmasligi.
> 3. **Homoscedasticity (Gomoskedastiklik):** Qoldiqlar dispersiyasining barcha qiymatlar bo‘ylab tengligi.
> 4. **Normality of Residuals (Xatoliklarning normal taqsimlanishi):** Xatoliklar o‘rtachasi 0 bo‘lgan Gauss taqsimotiga ega bo‘lishi.
> 5. **No Multicollinearity (Multikollinearlikning yo‘qligi):** Kiruvchi ustunlarning bir-biriga haddan tashqari qaram bo‘lmasligi.

### 1. Linearity (Chiziqlilik sharti)
Kiruvchi o‘zgaruvchi ($X$) va chiquvchi nishon ($Y$) o‘rtasidagi bog‘liqlik tabiatan to‘g‘ri chiziqli bo‘lishi shart.
* **Buzilishi:** Agar ma’lumotlar parabola (U-shakli) yoki eksponensial xususiyatga ega bo‘lsa (masalan, uylarning yoshi 0–5 yoshda qimmat, 20–30 yoshda arzon, 100 yillik tarixiy uylar esa yana keskin qimmat), ularga to‘g‘ri chiziq tortish tizimli xatolikka olib keladi.
* **Tekshirish va yechim:** $X$ va $Y$ ning sochma grafigini (Scatter Plot) chizish orqali vizual tekshiriladi. Agar nochiziqlilik sezilsa, Polynomial Features (darajali xususiyatlar) yoki logarifmik transformatsiyalar qo‘llaniladi.

### 2. Independence of Errors (Xatoliklarning mustaqilligi)
Har bir kuzatuvdagi qoldiq xatolik boshqa kuzatuvlarning xatoliklariga bog‘liq bo‘lmasligi, ya’ni avtokorrelyatsiya mavjud bo‘lmasligi lozim.
* **Buzilishi:** Ushbu muammo asosan vaqt qatorlarida (Time Series — masalan, aksiya narxlari yoki daryo oqimi sathi) uchraydi. Bugungi kundagi bashorat xatosi ertangi kun xatosi uchun zanjirdek asos bo‘lib xizmat qiladi. Bunday ma’lumotlarda oddiy chiziqli regressiya o‘rniga ARIMA yoki SARIMA modellari ishlatilishi shart.

### 3. Homoscedasticity (Gomoskedastiklik — Xatolar dispersiyasining bir xilligi)
Model qoldirgan xatoliklarning tarqoqligi (dispersiyasi) $X$ ning butun o‘qi bo‘ylab bir xil kenglikdagi koridorda yotishi shart.
* **Buzilishi (Geteroskedastiklik — Heteroscedasticity):** Agar $X$ o‘sib borgani sari xatoliklar karnay (rupor) kabi kengayib borsa, bu shart buzilgan hisoblanadi. Masalan, arzon uylarda (20,000\$) model 500\$ adashadi, lekin qimmat uylarda (2,000,000\$) adashish 500,000\$ ga yetadi. Bu holatda $Y$ nishoniga logarifmik o‘zgartirish ($\log(Y)$) qo‘llash tavsiya etiladi.

### 4. Normality of Residuals (Xatoliklarning normal taqsimlanishi)
Model qoldirgan xatoliklar ($e_i$) o‘rtacha qiymati nolga teng bo‘lgan Gauss (qo‘ng‘iroqsimon) normal taqsimotiga bo‘ysunishi kerak. Agar xatolar normal taqsimlanmasa, hisoblangan p-value qiymatlari va ishonchlilik intervallari (confidence intervals) noto‘g‘ri chiqadi.

### 5. No Multicollinearity (Multikollinearlikning yo‘qligi)
Ko‘p o‘zgaruvchili regressiyada kiruvchi omillar bir-biri bilan o‘ta yuqori korrelyatsiyaga ega bo‘lmasligi shart. Masalan, "uy maydoni kv.m da" va "uy maydoni kv.futda" kabi egizak ustunlar bir vaqtda berilsa, $(\mathbf{X}^T \mathbf{X})$ matritsasi singulyar bo‘lib, koeffitsiyentlar beqarorlashadi va sun’iy ravishda haddan tashqari ulkan qiymatlarga sakrab ketadi.

---

## 8. 1-Kitob Qo‘shimchasi: Qoldiqlar Tahlili va Baholash Metrikalari

### A. Qoldiqlar Diagnostikasi (Residual Analysis)
Model qurib bo‘lingach, uning sog‘lomligini tekshirish uchun **Residual vs Fitted** grafigi chiziladi:
* Gorizontal $X$ o‘qiga model bergan bashoratlar ($\hat{y}$),
* Vertikal $Y$ o‘qiga esa qoldiq xatoliklar ($e_i = y_i - \hat{y}_i$) qo‘yiladi.

> **Mukammallik Mezoni:** Grafikdagi nuqtalar hech qanday geometrik shaklsiz, egri chiziqsiz yoki karnaysimon koridorsiz, xuddi tungi osmondagi yulduzlardek betartib **"Oq shovqin" (White Noise)** kabi nol chizig‘i atrofida bir tekis sochilib yotishi kerak. Agar nuqtalarda qandaydir egri shakl yoki qonuniyat ko‘rinsa, demak model ma’lumotdagi muhim qonuniyatni ilg‘ay olmagan.

### B. Baholash Metrikalari (Evaluation Metrics)
Model aniqligini o‘lchash uchun quyidagi asosiy metrikalardan foydalaniladi:

1. **Mean Absolute Error (MAE — O‘rtacha mutlaq xatolik):**

$$\text{MAE} = \frac{1}{m} \sum_{i=1}^m |y_i - \hat{y}_i|$$

O‘rtacha xatoni dollar yoki kv.m kabi sof real birlikda ifodalaydi. Xatoliklar modulini olgani uchun anomaliyalarga (outliers) nisbatan ancha chidamli hisoblanadi.

2. **Mean Squared Error (MSE) va Root Mean Squared Error (RMSE):**

$$\text{MSE} = \frac{1}{m} \sum_{i=1}^m (y_i - \hat{y}_i)^2, \quad \text{RMSE} = \sqrt{\text{MSE}}$$

RMSE eng keng qo‘llaniladigan metrikadir. U katta adashishlarni kvadrat orqali qattiq jazolaydi va o‘lchov birligini asl nishon o‘lchamiga qaytaradi.

3. **Determinatsiya Koeffitsiyenti ($R^2$ Score):**

$$R^2 = 1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}} = 1 - \frac{\sum_{i=1}^m (y_i - \hat{y}_i)^2}{\sum_{i=1}^m (y_i - \bar{y})^2}$$

$R^2$ ko‘rsatkichi modelimiz nishon o‘zgaruvchidagi mavjud dispersiyaning (o‘zgaruvchanlikning) qancha ulushini tushuntira olayotganini ko‘rsatadi:
* $R^2 = 1.0$ — Model barcha nuqtalarni 100% aniqlik bilan topgan.
* $R^2 = 0.0$ — Model har qanday kiritish uchun shunchaki o‘rtacha qiymat $\bar{y}$ ni qaytarishdan nariga o‘ta olmagan.
* $R^2 < 0.0$ — Model shunchalik yomonki, hatto oddiy o‘rtacha qiymatni aytishdan ham battarroq adashmoqda.

---

## 9. 1-Kitob Qo‘shimchasi: Regulyarizatsiya va Muhandislik Darslari

Oddiy chiziqli regressiya o‘quv ma’lumotlaridagi shovqinlarga haddan tashqari moslashib ketganda **Overfitting (ortiqcha moslashish)** xavfi yuzaga keladi. Buning oldini olish uchun koeffitsiyentlar kattaligiga sun’iy jarima (penalty) kiritiladi:

### A. Ridge va Lasso Regressiyalari
* **Ridge ($L_2$ regulyarizatsiya):** Xarajat funksiyasiga vaznlar kvadratlarining yig‘indisi qo‘shiladi:

$$J(\boldsymbol{\beta}) = \text{MSE} + \alpha \sum_{j=1}^n \beta_j^2$$

U barcha koeffitsiyentlarni mutanosib ravishda qisqartiradi, biroq ularni mutlaqo nolga tushirmaydi.

* **Lasso ($L_1$ regulyarizatsiya — Least Absolute Shrinkage and Selection Operator):** Xarajat funksiyasiga vaznlarning mutlaq modullari yig‘indisi qo‘shiladi:

$$J(\boldsymbol{\beta}) = \text{MSE} + \alpha \sum_{j=1}^n |\beta_j|$$

Lasso ahamiyatsiz, shovqinli yoki multikollinear ustunlarning koeffitsiyentlarini **aynan sof nolga ($0.0000$) tenglashtirib yo‘q qiladi**. Shu sababli Lasso avtomatik **Feature Selection (Eng muhim omillarni tanlab olish)** mexanizmi sifatida beqiyos qiymatga ega.

### B. Texnik Suhbatlar (Interview Questions) Uchun Oltin Xulosalar
1. **Nega regulyarizatsiyadan oldin ustunlarni masshtablash (Scaling) qat’iy shart?**  
   Chunki regulyarizatsiya jarimasi barcha $\beta_j$ koeffitsiyentlariga bir xil jazo beradi. Agar bir ustunning qiymati millionlarda (masalan, masofa metrda), ikkinchisi 1–2 xonali (xonalar soni) bo‘lsa, ularning koeffitsiyentlari turli masshtabda bo‘ladi. Natijada jarima katta sonli ustunning vaznini nohaq ezib tashlaydi. Shuning uchun `StandardScaler` yordamida barcha ustunlar o‘rtachasi 0 va dispersiyasi 1 ga keltirilishi shart.
2. **Qachon Normal Equation ishlamay qoladi?**  
   Agar ustunlar soni qatorlar sonidan ko‘p bo‘lsa ($n > m$) yoki multikollinearlik mavjud bo‘lsa, $(\mathbf{X}^T \mathbf{X})$ matritsasi singulyar bo‘lib qoladi. Bunday paytda yo SVD psevdo-teskarisi ($\mathbf{X}^+$) yoki Lasso regulyarizatsiyasi qo‘llaniladi.

---

## 10. Amaliy Dasturlash: NumPy (Noldan) va Scikit-Learn

Quyidagi to‘liq Python skripti bitta kiruvchi omil uchun sun’iy ma’lumotlar generatsiya qiladi, Normal Equation matematikasini NumPy yordamida qadamma-qadam hisoblaydi va natijani sanoat standarti bo‘lgan Scikit-Learn kutubxonasi bilan taqqoslaydi:

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Sun'iy ma'lumotlar yaratish: y = 4 + 3*X + Gauss shovqini
np.random.seed(42)
m = 100
X = 2 * np.random.rand(m, 1)
y = 4 + 3 * X + np.random.randn(m, 1)

# =====================================================================
# USUL 1: NUMPY YORDAMIDA NOLDAN (Normal Equation formulasi)
# Formula: beta = (X_b.T @ X_b)^(-1) @ X_b.T @ y
# =====================================================================
# Intercept (bias) ko'payishi uchun 1 lardan iborat ustun qo'shamiz
X_b = np.c_[np.ones((m, 1)), X]

# Normal tenglama orqali parametrlarni hisoblaymiz
# np.linalg.inv() - teskari matritsa, @ - matritsaviy ko'paytirish
theta_best = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y

print("=== 1. NumPy (Normal Equation) Natijasi ===")
print(f"Intercept (a / beta_0): {theta_best[0][0]:.4f}")
print(f"Slope     (b / beta_1): {theta_best[1][0]:.4f}\n")

# =====================================================================
# USUL 2: SCIKIT-LEARN KUTUBXONASI BILAN
# =====================================================================
lin_reg = LinearRegression()
lin_reg.fit(X, y)

print("=== 2. Scikit-Learn Natijasi ===")
print(f"Intercept (lin_reg.intercept_): {lin_reg.intercept_[0]:.4f}")
print(f"Slope     (lin_reg.coef_)     : {lin_reg.coef_[0][0]:.4f}\n")

# Model bashorati va metrikalar
y_pred = lin_reg.predict(X)
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

print("=== Model Baholash Metrikalari ===")
print(f"MSE : {mse:.4f}")
print(f"RMSE: {np.sqrt(mse):.4f}")
print(f"R2  : {r2:.4f}")
```

Ushbu skript yordamida o‘tkazilgan hisob-kitoblar ko‘rsatadiki, sof chiziqli algebra formulalari orqali hisoblangan parametrlar Scikit-Learn kutubxonasi ishlab chiqqan natijalar bilan yuz foiz bir xil aniqlikda mos keladi.
