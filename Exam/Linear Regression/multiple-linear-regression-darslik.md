# Multiple Linear Regression (Ko'p O'zgaruvchili Chiziqli Regressiya): Mukammal Nazariy va Amaliy Darslik

Ushbu darslik **3-resurs** (`solving_linear_regression.pdf`) ning matematik va matritsaviy chiqarilishlari asosida, **2-resurs** (`Hands-On Machine Learning...`) ning ko'p o'lchamli vektor hisoblashlari, SVD va optimizatsiya tahlillari hamda **1-resurs** (`Classic ML algorithms.pdf`) ning multikollinearlik, koeffitsiyentlar interpretatsiyasi va muhandislik amaliyotlari bilan boyitilgan holda tayyorlandi.

---

## 1. Kirish va Geometrik Intuitsiya (Chiziqdan Gipertekislikka)

Oddiy chiziqli regressiyada (Simple Linear Regression) biz faqat bitta kiruvchi omil ($X$) asosida bitta natijani ($Y$) bashorat qildik. Masalan, faqat uyning maydoniga qarab uning narxini topish. 

Biroq real hayotda murakkab hodisalar faqat bitta sababga bog'liq bo'lmaydi. Masalan, uyning bozor narxini aniqlash uchun uning maydoni ($X_1$), xonalar soni ($X_2$), shahar markazigacha masofasi ($X_3$) va qurilgan yili ($X_4$) kabi ko'plab omillarni bir vaqtda hisobga olish zarur bo'ladi. Bunday masalalar **Multiple Linear Regression (Ko'p o'zgaruvchili chiziqli regressiya)** deb ataladi.

### Fazoviy Geometrik Mohiyat:
* **2D Fazo (1 ta $X$):** Ma'lumotlar tekislikda sochilgan nuqtalar bulutini hosil qiladi, model esa ularning o'rtasidan to'g'ri chiziq (*Line of Best-Fit*) tortadi.
* **3D Fazo (2 ta $X$):** Agar bizda 2 ta feature ($X_1$ va $X_2$) bo'lsa, ma'lumotlar 3 o'lchamli fazoda nuqtalar bulutiga aylanadi. Bu holda model ingichka chiziq emas, balki fazoda muallaq turuvchi tekis qog'oz varag'iga o'xshash **Tekislik (Plane)** o'tkazadi.
* **$k$-O'lchamli Fazo ($k$ ta $X$):** Agar omillar 3 ta, 10 ta yoki 1000 ta bo'lsa, biz 4D, 11D yoki 1001D fazoga o'tamiz. Inson miyasi 3 dan ortiq o'lchamni ko'ra olmasa-da, matematika qonunlari o'zgarmaydi. Ko'p o'lchamli fazoda o'tkazilgan silliq, tekis qaror yuzasi **Gipertekislik (Hyperplane)** deb ataladi.

---

## 2. Matematik Modelning Formulalanishi

Ko'p o'zgaruvchili model har bir kuzatuv uchun barcha kiruvchi omillarning vaznlangan yig'indisiga erkin hadni qo'shish orqali ifodalanadi.

### A. Har bir kuzatuv uchun skalyar tenglama
Bizda $n$ ta kuzatuv (qator) va $k$ ta mustaqil omil (ustun) mavjud bo'lsin. Har bir $i$-kuzatuv ($i = 1, 2, \dots, n$) uchun haqiqiy qiymat tenglamasi:

$$y_i = a + b_1 x_{i,1} + b_2 x_{i,2} + \dots + b_k x_{i,k} + \varepsilon_i$$

Model beradigan bashorat (Predicted value) tenglamasi:

$$\hat{y}_i = a + \sum_{j=1}^k b_j x_{i,j}$$

Formuladagi ramzlarning ma'nosi:
* **$y_i$** — $i$-kuzatuvdagi haqiqiy maqsadli qiymat (Actual target, masalan, $i$-uyning haqiqiy narxi).
* **$\hat{y}_i$** ($y$-hat) — modelimiz gipertekislik bo'yicha hisoblab bergan nazariy qiymat (Predicted value).
* **$x_{i,j}$** — $i$-kuzatuvning $j$-belgisi (masalan, $i$-uyning $j$-xususiyati).
* **$a$** (yoki $\beta_0$, $\theta_0$) — **Intercept (Erkin had / Bias):** barcha $k$ ta omil $0$ ga teng bo'lgandagi bazaviy boshlang'ich qiymat ($X_1 = X_2 = \dots = X_k = 0$).
* **$b_j$** (yoki $\beta_j$, $\theta_j$) — **Qiyalik koeffitsiyentlari (Weights / Slopes):** har bir $j$-omilning shaxsiy ta'sir vazni. U boshqa barcha omillar o'zgarmas deb qotirib qo'yilganda (*ceteris paribus*), aynan $j$-omil $1$ birlikka oshganda $Y$ qanchaga o'zgarishini ko'rsatadi.
* **$\varepsilon_i$** (yoki $e_i$) — **Qoldiq xatolik (Residual / Error term):** haqiqiy qiymat bilan model bashorati o'rtasidagi farq: $e_i = y_i - \hat{y}_i$.

---

## 3. Optimizatsiya Mezoni: Xatolik Funksiyasi (Cost Function)

Model eng ideal gipertekislikni topishi uchun barcha kuzatuvlar bo'yicha xatoliklarning kvadratik yig'indisi — **Residual Sum of Squares (RSS / SSE)** minimallashtirilishi shart:

$$f(a, b_1, b_2, \dots, b_k) = \sum_{i=1}^n \left(y_i - \hat{y}_i\right)^2 = \sum_{i=1}^n \left( y_i - \left(a + \sum_{j=1}^k b_j x_{i,j}\right) \right)^2$$

Mashinali o'rganishda umumiy ma'lumotlar soniga bo'lingan o'rtacha kvadratik xato (MSE) ishlatiladi:

$$\text{MSE} = J(a, b_1, \dots, b_k) = \frac{1}{n} \sum_{i=1}^n \left( y_i - \left(a + \sum_{j=1}^k b_j x_{i,j}\right) \right)^2$$

Funksiyani $n$ ga bo'lish optimallashtirish nuqtasini o'zgartirmaydi, chunki ixtiyoriy musbat konstantaga bo'lish minimum koordinatasini saqlab qoladi.

---

## 4. Matematik Isbot: Hosila Olish va Chiqarilish (Qadamma-qadam Derivation)

Bizning maqsadimiz — $f(a, b_1, \dots, b_k)$ funksiyasini minimumga keltiruvchi $(k+1)$ ta noma'lum parametrni ($a, b_1, b_2, \dots, b_k$) topishdir.

Matematik analiz qoidasiga ko'ra, funksiyaning eng quyi minimum nuqtasida uning **har bir noma'lum parametr bo'yicha olingan xususiy hosilalari bir vaqtda 0 ga teng bo'lishi shart**:

$$\begin{cases} \dfrac{\partial f}{\partial a} = 0 \\[2ex] \dfrac{\partial f}{\partial b_j} = 0, \quad \text{har bir } j = 1, 2, \dots, k \text{ uchun} \end{cases}$$

Qisqartirish qulay bo'lishi uchun $i$-kuzatuvdagi xatolikni $u_i$ deb belgilaymiz:

$$u_i = y_i - a - \sum_{m=1}^k b_m x_{i,m}$$

Shunda biz minimallashtirayotgan funksiya: $f = \sum_{i=1}^n u_i^2$. Murakkab funksiyani zanjir qoidasi (Chain Rule) bo'yicha differensiallaymiz:

$$\frac{\partial f}{\partial \theta} = \sum_{i=1}^n 2 u_i \cdot \frac{\partial u_i}{\partial \theta}$$

---

### 1-qadam: Erkin had $a$ bo'yicha xususiy hosila olish

$a$ bo'yicha hosila olganda, boshqa barcha o'zgaruvchilar ($b_j, x_{i,j}, y_i$) o'zgarmas (konstanta) hisoblanadi:

$$\frac{\partial u_i}{\partial a} = \frac{\partial}{\partial a} \left( y_i - a - \sum_{m=1}^k b_m x_{i,m} \right) = -1$$

Hosila formulasiga qo'yamiz va 0 ga tenglaymiz:

$$\frac{\partial f}{\partial a} = -2 \sum_{i=1}^n \left( y_i - a - \sum_{j=1}^k b_j x_{i,j} \right) = 0$$

$-2$ ga bo'lib yuboramiz va yig'indilarni ajratamiz:

$$\sum_{i=1}^n y_i - \sum_{i=1}^n a - \sum_{i=1}^n \left( \sum_{j=1}^k b_j x_{i,j} \right) = 0$$

$\sum_{i=1}^n a = n \cdot a$ ekanligini hisobga olib, yig'indilar tartibini almashtirsak, **1-asosiy tenglama** kelib chiqadi:

$$\sum_{i=1}^n y_i = n \cdot a + \sum_{j=1}^k b_j \left( \sum_{i=1}^n x_{i,j} \right)$$

---

### 2-qadam: Ixtiyoriy $b_j$ koeffitsiyenti bo'yicha xususiy hosila olish

Endi aynan tanlangan bitta $b_j$ parametri bo'yicha hosila olamiz. Qolgan barcha parametrlar ($a$ va $b_j$ dan boshqa barcha $b_m$ lar) konstanta sanaladi:

$$\frac{\partial u_i}{\partial b_j} = \frac{\partial}{\partial b_j} \left( y_i - a - b_1 x_{i,1} - \dots - b_j x_{i,j} - \dots - b_k x_{i,k} \right) = -x_{i,j}$$

Zanjir qoidasiga ko'ra:

$$\frac{\partial f}{\partial b_j} = -2 \sum_{i=1}^n x_{i,j} \left( y_i - a - \sum_{m=1}^k b_m x_{i,m} \right) = 0$$

$-2$ ga bo'lib, $x_{i,j}$ ni qavs ichiga ko'paytirib chiqamiz:

$$\sum_{i=1}^n x_{i,j} y_i - a \sum_{i=1}^n x_{i,j} - \sum_{i=1}^n x_{i,j} \left( \sum_{m=1}^k b_m x_{i,m} \right) = 0$$

Bu yerdan har bir $j = 1, 2, \dots, k$ uchun **$k$ ta tenglamalar oilasi** hosil bo'ladi:

$$\sum_{i=1}^n y_i x_{i,j} = a \sum_{i=1}^n x_{i,j} + \sum_{m=1}^k b_m \left( \sum_{i=1}^n x_{i,j} x_{i,m} \right)$$

---

### 3-qadam: Tenglamalar sistemasining to'liq matritsa shakliga kelishi

Yuqoridagi 1-qadamdagi 1 ta tenglama va 2-qadamdagi $k$ ta tenglamani birlashtirsak, jami $(k+1)$ ta tenglamadan iborat chiziqli algebraik sistema paydo bo'ladi:

$$\begin{cases}
n \cdot a + b_1 \sum x_{i,1} + b_2 \sum x_{i,2} + \dots + b_k \sum x_{i,k} = \sum y_i \\
a \sum x_{i,1} + b_1 \sum x_{i,1}^2 + b_2 \sum x_{i,1}x_{i,2} + \dots + b_k \sum x_{i,1}x_{i,k} = \sum y_i x_{i,1} \\
a \sum x_{i,2} + b_1 \sum x_{i,2}x_{i,1} + b_2 \sum x_{i,2}^2 + \dots + b_k \sum x_{i,2}x_{i,k} = \sum y_i x_{i,2} \\
\quad \vdots \\
a \sum x_{i,k} + b_1 \sum x_{i,k}x_{i,1} + b_2 \sum x_{i,k}x_{i,2} + \dots + b_k \sum x_{i,k}^2 = \sum y_i x_{i,k}
\end{cases}$$

Ushbu ulkan sistemani matritsaviy ko'rinishda yozamiz:

$$\begin{pmatrix}
n & \sum_{i=1}^n x_{i,1} & \sum_{i=1}^n x_{i,2} & \cdots & \sum_{i=1}^n x_{i,k} \\
\sum_{i=1}^n x_{i,1} & \sum_{i=1}^n x_{i,1}^2 & \sum_{i=1}^n x_{i,1}x_{i,2} & \cdots & \sum_{i=1}^n x_{i,1}x_{i,k} \\
\sum_{i=1}^n x_{i,2} & \sum_{i=1}^n x_{i,2}x_{i,1} & \sum_{i=1}^n x_{i,2}^2 & \cdots & \sum_{i=1}^n x_{i,2}x_{i,k} \\
\vdots & \vdots & \vdots & \ddots & \vdots \\
\sum_{i=1}^n x_{i,k} & \sum_{i=1}^n x_{i,k}x_{i,1} & \sum_{i=1}^n x_{i,k}x_{i,2} & \cdots & \sum_{i=1}^n x_{i,k}^2
\end{pmatrix}
\begin{pmatrix}
a \\
b_1 \\
b_2 \\
\vdots \\
b_k
\end{pmatrix}
=
\begin{pmatrix}
\sum_{i=1}^n y_i \\
\sum_{i=1}^n y_i x_{i,1} \\
\sum_{i=1}^n y_i x_{i,2} \\
\vdots \\
\sum_{i=1}^n y_i x_{i,k}
\end{pmatrix}$$

---

### 4-qadam: Dizayn Matritsasi va Normal Tenglamaning Kelib Chiqishi

Endi ma'lumotlarimizni ixcham matritsalar ko'rinishida belgilaymiz. Erkin had $a$ parametrini umumiy vektor ichiga singdirish maqsadida ma'lumotlar matritsasining 0-ustuniga faqat 1 lardan iborat sun'iy ustun (*dummy feature*) qo'shamiz.

Dizayn matritsasi $\mathbf{X}$ ($n \times (k+1)$ o'lchamli):

$$\mathbf{X} = \begin{pmatrix}
1 & x_{1,1} & x_{1,2} & \cdots & x_{1,k} \\
1 & x_{2,1} & x_{2,2} & \cdots & x_{2,k} \\
\vdots & \vdots & \vdots & \ddots & \vdots \\
1 & x_{n,1} & x_{n,2} & \cdots & x_{n,k}
\end{pmatrix}$$

Noma'lum parametrlar vektori $\boldsymbol{\beta}$ ($(k+1) \times 1$ o'lchamli) va maqsad vektori $\mathbf{y}$ ($n \times 1$ o'lchamli):

$$\boldsymbol{\beta} = \begin{pmatrix} a \\ b_1 \\ b_2 \\ \vdots \\ b_k \end{pmatrix}, \quad \mathbf{y} = \begin{pmatrix} y_1 \\ y_2 \\ \vdots \\ y_n \end{pmatrix}$$

Endi $\mathbf{X}^T \mathbf{X}$ ko'paytmasini tekshirib ko'ring:
* $\mathbf{X}^T$ ning 1-qatori $(1, 1, \dots, 1)$ ni $\mathbf{X}$ ning 1-ustuni $(1, 1, \dots, 1)^T$ ga ko'paytirsak: $\sum_{i=1}^n 1 = n$ chiqadi.
* $\mathbf{X}^T$ ning 1-qatorini $\mathbf{X}$ ning $j$-ustuniga ko'paytirsak: $\sum_{i=1}^n x_{i,j}$ chiqadi.
* $\mathbf{X}^T$ ning $j$-qatorini $\mathbf{X}$ ning $m$-ustuniga ko'paytirsak: $\sum_{i=1}^n x_{i,j} x_{i,m}$ chiqadi.

Demak, yuqoridagi ulkan $(k+1) \times (k+1)$ kvadrat matritsa aynan **$\mathbf{X}^T \mathbf{X}$** ga teng. Xuddi shunday, o'ng tomondagi ustun vektor aynan **$\mathbf{X}^T \mathbf{y}$** ga teng.

Natijada murakkab tenglamalar sistemasi bitta elegant matritsa tenglamasiga aylanadi:

$$\mathbf{X}^T \mathbf{X} \boldsymbol{\beta} = \mathbf{X}^T \mathbf{y}$$

Ikkala tomonni chapdan $(\mathbf{X}^T \mathbf{X})^{-1}$ teskari matritsasiga ko'paytirsak, analitik yopiq yechim — **Normal Tenglama (Normal Equation)** hosil bo'ladi:

$$\boldsymbol{\beta} = \left(\mathbf{X}^T \mathbf{X}\right)^{-1} \mathbf{X}^T \mathbf{y}$$

---

### 5-qadam: Vektor-Matritsa Hosilasi (Matrix Calculus Isboti)

Yuqoridagi natijani matritsalar algebrasining qisqa va qudratli qoidalari orqali ham isbotlash mumkin.

Xatoliklar vektori: $\mathbf{e} = \mathbf{y} - \mathbf{X}\boldsymbol{\beta}$.

Xarajat funksiyasi qoldiqlar vektorining o'z-o'ziga skalyar ko'paytmasidir:

$$J(\boldsymbol{\beta}) = \mathbf{e}^T \mathbf{e} = (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^T (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})$$

Qavslarni transponirlash qoidasi bo'yicha ochamiz ($(A - B)^T = A^T - B^T$ va $(AB)^T = B^T A^T$):

$$J(\boldsymbol{\beta}) = (\mathbf{y}^T - \boldsymbol{\beta}^T \mathbf{X}^T) (\mathbf{y} - \mathbf{X}\boldsymbol{\beta}) = \mathbf{y}^T \mathbf{y} - \mathbf{y}^T \mathbf{X}\boldsymbol{\beta} - \boldsymbol{\beta}^T \mathbf{X}^T \mathbf{y} + \boldsymbol{\beta}^T \mathbf{X}^T \mathbf{X} \boldsymbol{\beta}$$

$\mathbf{y}^T \mathbf{X}\boldsymbol{\beta}$ ifodasi skalyar son bo'lgani sababli, uning transponirlangani o'ziga teng: $(\mathbf{y}^T \mathbf{X}\boldsymbol{\beta})^T = \boldsymbol{\beta}^T \mathbf{X}^T \mathbf{y}$. Shuning uchun o'rtadagi ikki had qo'shiladi:

$$J(\boldsymbol{\beta}) = \mathbf{y}^T \mathbf{y} - 2 \boldsymbol{\beta}^T \mathbf{X}^T \mathbf{y} + \boldsymbol{\beta}^T (\mathbf{X}^T \mathbf{X}) \boldsymbol{\beta}$$

Matritsali hosila olish qoidalari:
1. $\dfrac{\partial (\mathbf{y}^T \mathbf{y})}{\partial \boldsymbol{\beta}} = \mathbf{0}$
2. $\dfrac{\partial (\boldsymbol{\beta}^T \mathbf{z})}{\partial \boldsymbol{\beta}} = \mathbf{z} \implies \dfrac{\partial (2 \boldsymbol{\beta}^T \mathbf{X}^T \mathbf{y})}{\partial \boldsymbol{\beta}} = 2 \mathbf{X}^T \mathbf{y}$
3. $\dfrac{\partial (\boldsymbol{\beta}^T \mathbf{A} \boldsymbol{\beta})}{\partial \boldsymbol{\beta}} = 2 \mathbf{A} \boldsymbol{\beta}$ (agar $\mathbf{A}$ simmetrik bo'lsa; $\mathbf{X}^T \mathbf{X}$ esa har doim simmetrikdir)

Hosilasini hisoblab, nol vektorga tenglaymiz:

$$\nabla_{\boldsymbol{\beta}} J(\boldsymbol{\beta}) = -2 \mathbf{X}^T \mathbf{y} + 2 \mathbf{X}^T \mathbf{X} \boldsymbol{\beta} = \mathbf{0}$$

$$2 \mathbf{X}^T \mathbf{X} \boldsymbol{\beta} = 2 \mathbf{X}^T \mathbf{y} \implies \mathbf{X}^T \mathbf{X} \boldsymbol{\beta} = \mathbf{X}^T \mathbf{y}$$

$$\boldsymbol{\beta} = \left(\mathbf{X}^T \mathbf{X}\right)^{-1} \mathbf{X}^T \mathbf{y}$$

Isbot to'liq yakunlandi.

---

## 5. Matritsalar O'lchami va Ko'paytirish Qoidalari

Formulani dasturlashda xatolikka yo'l qo'ymaslik uchun har bir matritsaning o'lchamlarini aniq tushunish shart.

### Matritsa ko'paytmasining oltin qoidasi:
$A$ matritsaning ustunlar soni $B$ matritsaning qatorlar soniga teng bo'lsagina ko'paytirish mumkin:
$$(m \times n) \times (n \times p) \longrightarrow (m \times p)$$

### Normal Tenglamadagi O'lchamlar Zanjiri:
| Komponent | Matematik Belgilanishi | O'lchami (Shape) | Izoh |
| :--- | :--- | :--- | :--- |
| $\mathbf{X}$ | Dizayn matritsasi | $n \times (k+1)$ | $n$ ta namuna, $k$ ta omil + 1 ta dummy ustun |
| $\mathbf{X}^T$ | Transponirlangan matritsa | $(k+1) \times n$ | Qatorlar va ustunlar o'rni almashgan |
| $\mathbf{X}^T \mathbf{X}$ | Gram matritsasi | $(k+1) \times (k+1)$ | Kvadrat va simmetrik matritsa |
| $(\mathbf{X}^T \mathbf{X})^{-1}$ | Teskari matritsa | $(k+1) \times (k+1)$ | Kvadrat matritsaning teskarisi |
| $\mathbf{y}$ | Haqiqiy maqsad vektori | $n \times 1$ | Har bir namunaning haqiqiy javobi |
| $\mathbf{X}^T \mathbf{y}$ | Loyihalash vektori | $(k+1) \times 1$ | Ustun vektor |
| $\boldsymbol{\beta}$ | Natijaviy parametrlar | $(k+1) \times 1$ | 1 ta intercept ($a$) va $k$ ta qiyalik ($b_j$) |

Bashorat qilish bosqichida yangi ma'lumotlar matritsasi $\mathbf{X}_{\text{new}}$ ($m_{\text{new}} \times (k+1)$) parametrlar vektoriga ko'paytiriladi:
$$\hat{\mathbf{y}} = \mathbf{X}_{\text{new}} \boldsymbol{\beta} \quad \implies \quad [m_{\text{new}} \times (k+1)] \times [(k+1) \times 1] = [m_{\text{new}} \times 1]$$

---

## 6. Hisoblash Murakkabligi, SVD va Gradient Descent (2-resurs Chuqurligi)

Normal tenglama yopiq ko'rinishdagi analitik yechim bo'lsa-da, katta hajmdagi ma'lumotlarda uning jiddiy muhandislik cheklovlari yuzaga keladi.

### 1. Vaqt va Xotira Murakkabligi (Time & Space Complexity)
* $(\mathbf{X}^T \mathbf{X})$ matritsasining teskarisini hisoblash amali uning o'lchamiga nisbatan taxminan $\mathcal{O}(k^{2.4})$ dan $\mathcal{O}(k^3)$ gacha hisoblash vaqtini talab qiladi (bu yerda $k$ — ustunlar soni).
* Agar sizda ustunlar soni 2 barobar oshsa, hisoblash vaqti $2^3 = 8$ barobar sekinlashadi.
* Agar datasetda 100,000 ta ustun (masalan, matn tahlilida so'zlar lug'ati) bo'lsa, $(100,000 \times 100,000)$ o'lchamli matritsani teskarilash kompyuter operativ xotirasi (RAM) to'lib ketishiga (*Out Of Memory*) va tizimning qulashiga olib keladi.

### 2. SVD va Mur-Penrouz Psevdo-Teskari Matritsasi
Scikit-Learn kutubxonasidagi `LinearRegression` klassi to'g'ridan-to'g'ri `inv()` funksiyasini ishlatmaydi. Buning o'rniga u **SVD (Singular Value Decomposition — Yakkama-yakka qiymatlarga ajratish)** usuliga asoslangan `scipy.linalg.lstsq()` funksiyasidan foydalanadi:

$$\boldsymbol{\beta} = \mathbf{X}^+ \mathbf{y}$$

Bu yerda $\mathbf{X}^+$ — Mur-Penrouz psevdo-teskari matritsasi (*Moore–Penrose pseudoinverse*) bo'lib, u quyidagicha hisoblanadi:
$$\mathbf{X} = \mathbf{U} \mathbf{\Sigma} \mathbf{V}^T \implies \mathbf{X}^+ = \mathbf{V} \mathbf{\Sigma}^+ \mathbf{U}^T$$

SVD ning afzalliklari:
1. Hisoblash murakkabligi taxminan $\mathcal{O}(k^2)$ bo'lib, oddiy teskari matritsaga qaraganda ancha tez hisoblanadi.
2. Agar $\mathbf{X}^T \mathbf{X}$ matritsasi singular (determinanti 0 ga teng, teskarisi mavjud bo'lmagan) bo'lsa ham, SVD barqaror va yagona optimal yechimni topib beradi.

### 3. Gradient Descent (Katta ma'lumotlar uchun yagona yechim)
Ustunlar soni millionlab, qatorlar soni yuz millionlab bo'lgan holatlarda matritsa amallari ishlamaydi. Bunday sharoitda **Gradient Descent (Gradientli tushish)** algoritmidan foydalaniladi:
* Parametrlar tasodifiy sonlar bilan boshlanadi.
* Har bir qadamda xarajat funksiyasining gradient vektori hisoblanadi:
$$\nabla_{\boldsymbol{\theta}} \text{MSE}(\boldsymbol{\theta}) = \frac{2}{m} \mathbf{X}^T (\mathbf{X}\boldsymbol{\theta} - \mathbf{y})$$
* Parametrlar gradientning manfiy yo'nalishi bo'ylab siljitiladi:
$$\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta \nabla_{\boldsymbol{\theta}} \text{MSE}(\boldsymbol{\theta})$$

---

## 7. Amaliy Muhandislik Talablari (1-kitob Qo'shimchalari)

Bir nechta o'zgaruvchilar bilan ishlashda 1-resursda yoritilgan quyidagi amaliy muhandislik jihatlarini inobatga olish shart:

### A. Koeffitsiyentlarning Amaliy Talqini (Interpretability)
Multiple Regression ning eng katta kuchi — bu uning mutlaq shaffofligidir (*White-box model*).
Model o'qitilgach, har bir $\beta_j$ koeffitsiyenti biznes egalariga aniq tushuntirish beradi:
* "Hurmatli mijoz, model natijasiga ko'ra, xonalar soni va uy maydoni o'zgarmagan holda, shahar markazigacha masofa har 1 kilometrga qisqarsa, uy narxi o'rtacha 2,500 dollarga qimmatlaydi."

### B. Multikollinearlik (Multicollinearity) Xavfi
Agar kiruvchi omillar ichida bir-biri bilan kuchli korrelyatsiyaga ega (egizak) ustunlar bo'lsa:
* Matematik oqibat: $\mathbf{X}^T \mathbf{X}$ matritsasining determinant qiymati 0 ga yaqinlashadi, ya'ni matritsa deyarli singular holatga tushadi. Teskari matritsani hisoblashda raqamlar astronomik darajada oshib, beqarorlashadi.
* Amaliy oqibat: Model qaysi omil ko'proq ta'sir qilayotganini ajrata olmaydi. Bir ustunning koeffitsiyenti $+100,000$ bo'lsa, uning egizagi $-99,000$ bo'lib qoladi.
* Yechim: Korrelyatsiya matritsasini tahlil qilish, egizak ustunlardan birini o'chirish yoki Lasso ($L_1$) regulyarizatsiyasini qo'llash.

### C. Determinatsiya Koeffitsiyenti: $R^2$ va Adjusted $R^2$
Oddiy $R^2$ koeffitsiyentining jiddiy kamchiligi bor: modelga mutlaqo keraksiz, bema'ni ustunlar qo'shilsa ham (masalan, uy egasining oyoq kiyimi o'lchami), $R^2$ matematik sabablarga ko'ra asossiz ravishda o'sadi yoki kamaymaydi.

Shu sababli, ko'p o'zgaruvchili regressiyada **Adjusted $R^2$ (Tuzatilgan $R^2$)** ishlatiladi:

$$R^2_{\text{adj}} = 1 - \left[ \frac{(1 - R^2)(n - 1)}{n - k - 1} \right]$$

Bu yerda $n$ — namunalar soni, $k$ — omillar soni. Agar yangi qo'shilgan ustun model sifatini sezilarli darajada oshirmasa, formula $k$ ning kattalashgani hisobiga modelni jazolaydi va $R^2_{\text{adj}}$ pasayadi.

### D. Masshtablash (Feature Scaling) Majburiyati
Agar omillar turli birliklarda o'lchansa (masalan, maydon 50–200 kv.m, yillik daromad esa 20,000,000–100,000,000 so'm), qiyalik koeffitsiyentlarini solishtirib bo'lmaydi. Koeffitsiyentlar ta'sirini to'g'ri taqqoslash va ayniqsa regulyarizatsiya (Ridge, Lasso) jarayonida adolatli jazo qo'llash uchun barcha ustunlar `StandardScaler` yordamida standartlashtirilishi shart.

---

## 8. Python Dasturlash Kodi: NumPy va Scikit-Learn

Quyidagi kodda 3 ta omilga ega bo'lgan sun'iy dataset yaratiladi va Normal tenglama noldan NumPy yordamida hamda Scikit-Learn orqali hisoblanadi:

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. SUN'IY MA'LUMOTLARNI YARATISH (3 ta feature: X1, X2, X3)
# Haqiqiy qonuniyat: y = 5 + 2.5*X1 - 1.8*X2 + 4.0*X3 + shovqin
np.random.seed(42)
n_samples = 200

X1 = 2 * np.random.rand(n_samples, 1)
X2 = 3 * np.random.rand(n_samples, 1)
X3 = 1.5 * np.random.rand(n_samples, 1)

# X matritsasini birlashtiramiz (200 x 3)
X = np.hstack([X1, X2, X3])

# Haqiqiy y qiymatlari (Gaussian shovqin bilan)
noise = np.random.randn(n_samples, 1) * 0.2
y = 5.0 + 2.5 * X1 - 1.8 * X2 + 4.0 * X3 + noise

# =====================================================================
# USUL 1: NUMPY BILAN NOLDAN (Normal Equation orqali)
# Formula: beta = (X_b.T @ X_b)^(-1) @ X_b.T @ y
# =====================================================================
# Intercept (a / beta_0) uchun birinchi ustunga 1 lardan iborat ustun qo'shamiz
ones_col = np.ones((n_samples, 1))
X_b = np.hstack([ones_col, X])  # O'lchami: 200 x 4

# Normal tenglama
beta_best = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y

print("=" * 60)
print("1. NUMPY (NORMAL EQUATION) NATIJALARI:")
print(f"Intercept (a / Beta 0) : {beta_best[0][0]:.4f} (Haqiqiy: 5.0)")
print(f"Koeffitsiyent X1 (b1)  : {beta_best[1][0]:.4f} (Haqiqiy: 2.5)")
print(f"Koeffitsiyent X2 (b2)  : {beta_best[2][0]:.4f} (Haqiqiy: -1.8)")
print(f"Koeffitsiyent X3 (b3)  : {beta_best[3][0]:.4f} (Haqiqiy: 4.0)")

# =====================================================================
# USUL 2: SCIKIT-LEARN KUTUBXONASI BILAN (SVD asosida)
# =====================================================================
model = LinearRegression()
model.fit(X, y)

print("\n" + "=" * 60)
print("2. SCIKIT-LEARN NATIJALARI:")
print(f"Intercept (model.intercept_) : {model.intercept_[0]:.4f}")
print(f"Koeffitsiyentlar (model.coef_): {model.coef_[0].round(4)}")

# Model sifatini baholash
y_pred = model.predict(X)
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

# Adjusted R2 ni hisoblash
n = n_samples
k = X.shape[1]
adj_r2 = 1 - ((1 - r2) * (n - 1) / (n - k - 1))

print("\n" + "=" * 60)
print("3. MODEL METRIKALARI:")
print(f"MSE         : {mse:.4f}")
print(f"R2 Score    : {r2:.4f}")
print(f"Adjusted R2 : {adj_r2:.4f}")
print("=" * 60)
```
