# Logistik Regressiya: Nazariyadan Real Loyiha va Intervyugacha

Machine Learning olamiga kirib kelgan har bir muhandis ertami-kechmi nomi bilan odamni chalg'itadigan, ammo amaliyotda eng ko'p ishlatiladigan algoritmga duch keladi: **Logistik Regressiya (Logistic Regression)**. Garchi uning tarixiy nomida "Regressiya" so'zi qatnashsa-da, bu algoritm uy narxini yoki havo haroratini emas, balki obyektning qaysi **toifaga (sinfga)** tegishli ekanligini aniqlovchi 100% **Tasniflash (Classification)** vositasidir. U to'g'ridan-to'g'ri "Ha" yoki "Yo'q" deyishdan ko'ra chuqurroq ishlaydi — hodisaning yuz berish **ehtimolligini** hisoblaydi.

Ushbu darslikda biz Logistik Regressiyaning yuragini tashkil etuvchi matematikani qadam-baqadam his qilamiz, uning nega va qanday o'rganishini tushunamiz, Python va Scikit-Learn yordamida real tibbiy loyihani quramiz hamda texnik intervyularda eng ko'p beriladigan savollarga tayyorlanamiz.

---

## 1. Nega Oddiy Chiziqli Regressiya Tasniflashda Yaroqsiz?

Tasavvur qiling, siz Sietl shahrida tog'ga sayohatga (hiking) chiqmoqchisiz. Ertangi kun **Quyoshli (1)** bo'ladimi yoki **Yomg'irli (0)** — shuni havo haroratiga qarab oldindan bilmoqchisiz. Agar quyoshli bo'lsa, tog'ga chiqasiz; yomg'irli bo'lsa, issiq qahvaxonada qolasiz. Bu klassik **ikkilik tasniflash (binary classification)** masalasi, chunki natija faqat ikkita qiymatdan birini oladi: `0` (Yomg'ir) yoki `1` (Quyosh).

Agar bu masalaga oddiy Chiziqli Regressiya ($y = \beta_0 + \beta_1 x$) bilan yondashsak, jiddiy mantiqiy halokat yuz beradi. To'g'ri chiziq har ikki tomonga cheksiz o'sib ketaveradi. Natijada, juda issiq kunda model sizga "ertaga quyoshli bo'lish ehtimoli = 45.7" deyishi, sovuq kunda esa "-3.2" degan ma'nosiz son chiqarishi mumkin. Holbuki, matematikada ehtimollik hech qachon `0` dan kichik va `1` (100%) dan katta bo'la olmaydi.

Demak, bizga shunday bir matematik mexanizm kerakki, u chiziqli tenglamadan chiqqan har qanday yovvoyi sonni — u $+500$ bo'ladimi yoki $-100$ — muloyimlik bilan qat'iy **0 va 1 oralig'iga** siqib joylab bersin.

---

## 2. Sigmoid Funksiyasi: Cheksiz Sonlarni Ehtimollikka Aylantiruvchi "Sehrli Quticha"

Logistik Regressiyaning butun siri ikki bosqichli oddiy, ammo nihoyatda nafis jarayonda yashiringan: avval xususiyatlarning vaznli yig'indisini hisoblash, so'ngra uni **Sigmoid (yoki logistik) funksiyasi** orqali ehtimollikka aylantirish.

### 2.1. Chiziqli bashoratchi (Linear Predictor) va Vektor ko'rinishi

Birinchi qadamda model xuddi Chiziqli Regressiya kabi kiruvchi xususiyatlarni ($x_1, x_2, \dots, x_k$) ularga mos o'rganilgan vaznlarga ($\hat{\beta}_1, \hat{\beta}_2, \dots, \hat{\beta}_k$) ko'paytirib, ozod had ($\hat{\beta}_0$, ya'ni bias) bilan qo'shib chiqadi:

$$z = \hat{\beta}_0 + \hat{\beta}_1 x_1 + \hat{\beta}_2 x_2 + \dots + \hat{\beta}_k x_k$$

Bu yerda $z$ — chiziqli bashoratchi (linear predictor) bo'lib, u $-\infty$ dan $+\infty$ gacha bo'lgan istalgan haqiqiy sonni olishi mumkin. Amaliyotda va ilmiy adabiyotlarda barcha parametrlarni $\boldsymbol{\theta}$ vektorida, xususiyatlarni esa $x_0 = 1$ qo'shilgan $\mathbf{x}$ vektorida jamlab, bu tenglamani ixcham vektor ko'rinishida yozish qabul qilingan:

$$\hat{p} = h_{\boldsymbol{\theta}}(\mathbf{x}) = \sigma(\boldsymbol{\theta}^T \mathbf{x})$$

Bu ifodada $\hat{p}$ modelning kuzatuv `1`-sinfga tegishli bo'lishi haqidagi taxminiy ehtimolligi, $\boldsymbol{\theta}^T \mathbf{x}$ esa ikki vektorning skalyar ko'paytmasi (dot product) hisoblanadi.

### 2.2. Sigmoid formulasi va uning xatti-harakati

Endi o'sha cheksiz $z$ sonini `0` va `1` orasiga qamab beradigan Sigmoid funksiyasi bilan tanishamiz:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

Bu yerda $e$ — Eyler soni (taxminan $2.718$). Keling, ushbu formula qanday ishlashini uchta asosiy nuqtada tekshirib, uning mantiqini his qilib ko'ramiz. Quyidagi jadvalda $z$ ning turli qiymatlari uchun Sigmoid funksiyasi qanday javob qaytarishi ko'rsatilgan.

| $z$ (Chiziqli natija) | $e^{-z}$ qiymati | $\sigma(z) = \frac{1}{1 + e^{-z}}$ | Ma'nosi (Ehtimollik) |
| :--- | :--- | :--- | :--- |
| Juda katta musbat (masalan, $+20$) | Deyarli $0$ | $\approx \frac{1}{1 + 0} = 1$ | Deyarli 100% ishonch bilan **1-sinf** |
| Nol ($z = 0$) | $e^0 = 1$ | $\frac{1}{1 + 1} = 0.5$ | 50% — ikki sinf o'rtasidagi aniq chegara |
| Juda katta manfiy (masalan, $-20$) | Juda katta son | $\approx 0$ | Deyarli 0% — ishonch bilan **0-sinf** |

Grafikda chizilganda $\sigma(z)$ chiroyli **"S" harfi** shaklini hosil qiladi: uning pastki uchi hech qachon `0` dan pastga tushmaydi, yuqori uchi esa hech qachon `1` dan oshmaydi.

### 2.3. Logit va Log-Odds: $z$ aslida nimani anglatadi?

Intervyularda tez-tez beriladigan savollardan biri: *"Chiziqli qismdagi $z$ qiymati statistik jihatdan nimani bildiradi?"* Sigmoid funksiyasining teskari funksiyasi **logit** deb ataladi. Agar ehtimollik $p$ berilgan bo'lsa, hodisaning yuz berish shansining yuz bermaslik shansiga nisbati **Odds** ($\frac{p}{1 - p}$) deyiladi. Shu nisbatning logarifmi esa **Log-Odds** bo'lib, u aynan bizning $z$ qiymatimizga teng:

$$\text{logit}(p) = \log\left(\frac{p}{1 - p}\right) = \boldsymbol{\theta}^T \mathbf{x} = z$$

Ya'ni, model $0.80$ (80%) ehtimol bashorat qilganida, uning ichki chiziqli tenglamasi aslida $\log(0.80 / 0.20) = \log(4)$ qiymatini hisoblab bergan bo'ladi.

---

## 3. Model Qanday O'rganadi? Log-Loss, MLE va Gradient Descent

Bizda endi ehtimollik chiqaruvchi formula bor. Lekin model eng to'g'ri $\boldsymbol{\theta}$ (yoki $\hat{\beta}$) vaznlarini qayerdan topadi? Buning uchun modelga o'z xatolarini o'lchaydigan **Yo'qotish funksiyasi (Cost / Loss Function)** va shu xatoni kamaytiradigan **Optimizatsiya algoritmi** kerak.

### 3.1. Nega Chiziqli Regressiyadagi MSE bu yerda ishlamaydi?

Agar Sigmoid funksiyasidan chiqqan natijani Chiziqli Regressiyada ishlatiladigan O'rtacha Kvadratik Xatolik (MSE) formulasiga qo'ysak, yo'qotish funksiyasining grafigi tekis kosa shaklida emas, balki ko'plab chuqurlik va do'ngliklarga to'la (**non-convex**) bo'lib qoladi. Bunday notekis relyefda Gradient Descent algoritmi **lokal minimum**ga tushib qolib, haqiqiy eng yaxshi yechimni (global minimumni) topolmay adashib qoladi.

### 3.2. Log-Loss (Binary Cross-Entropy) va "Ishonch Jarimasi"

Shuning uchun Logistik Regressiya tasniflash uchun maxsus yaratilgan **Log-Loss (yoki Binary Cross-Entropy)** funksiyasidan foydalanadi. Bitta o'quv namunasi uchun xarajat funksiyasi quyidagicha ko'rinishga ega:

$$c(\boldsymbol{\theta}) = \begin{cases} -\log(\hat{p}) & \text{agar } y = 1 \text{ bo'lsa} \\ -\log(1 - \hat{p}) & \text{agar } y = 0 \text{ bo'lsa} \end{cases}$$

Bu formulaning psixologiyasi nihoyatda aqlli: u nafaqat modelning to'g'ri yoki noto'g'ri topganini, balki **o'z javobiga qanchalik ishonganini** ham baholaydi.

*   Agar haqiqiy bemor ($y = 1$) kelganda model $\hat{p} = 0.99$ (99% ishonch) desa, $-\log(0.99) \approx 0.01$ bo'ladi — deyarli nol jarima (mukofot).
*   Agar model o'sha bemorga ikkilanib $\hat{p} = 0.51$ desa, garchi 0.5 chegaradan o'tib to'g'ri sinfni topgan bo'lsa ham, $-\log(0.51)$ sezilarli jarima yozadi.
*   Eng og'ir holat: agar haqiqiy bemor ($y = 1$) kelganda model g'urur bilan $\hat{p} = 0.001$ (99.9% sog'lom!) desa, $-\log(0.001)$ logarifmik qonuniyatga ko'ra cheksizlikka intiluvchi **shafqatsiz jarima** beradi.

Butun $m$ ta namunadan iborat o'quv to'plami uchun umumiy Log-Loss funksiyasi ikkala holatni bitta chiroyli formulaga birlashtiradi:

$$J(\boldsymbol{\theta}) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log\left(\hat{p}^{(i)}\right) + \left(1 - y^{(i)}\right) \log\left(1 - \hat{p}^{(i)}\right) \right]$$

Bu yerda $y^{(i)}$ — $i$-namunaning haqiqiy yorlig'i (0 yoki 1), $\hat{p}^{(i)}$ esa modelning bashorat qilgan ehtimolligidir.

### 3.3. Maximum Likelihood Estimation (MLE) bilan bog'liqligi

Log-Loss shunchaki osmondan olingan formula emas. Statistikada parametrlarni topishning **Maksimal Ehtimollik Usuli (Maximum Likelihood Estimation — MLE)** mavjud. U kuzatilgan ma'lumotlarning yuz berish ehtimolligini (Likelihood) maksimal darajaga ko'taradigan parametrlarni izlaydi. Ko'plab ehtimolliklarni bir-biriga ko'paytirish kompyuterda sonlarning haddan tashqari kichrayib nolga aylanib ketishiga (**Numerical Underflow**) olib kelgani uchun matematiklar ko'paytmani yig'indiga aylantiruvchi logarifmni (Log-Likelihood) qo'llashadi:

$$\text{Log-Likelihood} = \sum_{i=1}^{m} \left[ y^{(i)} \log\left(\hat{p}^{(i)}\right) + \left(1 - y^{(i)}\right) \log\left(1 - \hat{p}^{(i)}\right) \right]$$

E'tibor bering: Log-Loss bu Log-Likelihood ning aynan manfiy (teskari) ishorali ko'rinishidir. Demak, **Log-Loss ni minimallashtirish — Log-Likelihood ni maksimallashtirish bilan aynan bir xil**!

### 3.4. Gradient Descent va Qavariqlik (Convexity) kafolati

Afsuski, Chiziqli Regressiyadagi Normal tenglama kabi Log-Loss ni bir zumda hisoblab beradigan tayyor yopiq formula (closed-form equation) mavjud emas. Ammo juda katta xushxabar bor: **Log-Loss funksiyasi qavariq (convex) hisoblanadi**. Bu shuni anglatadiki, uning grafigida faqat bitta global minimum bor va hech qanday lokal minimum tuzoqlari yo'q. Gradient Descent algoritmi qadam-baqadam pastga tushib, albatta eng optimal nuqtaga yetib boradi.

Har bir $\theta_j$ parametr bo'yicha qisman hosila (gradient komponenti) quyidagi sodda formula bilan hisoblanadi:

$$\frac{\partial}{\partial \theta_j} J(\boldsymbol{\theta}) = \frac{1}{m} \sum_{i=1}^{m} \left( \sigma(\boldsymbol{\theta}^T \mathbf{x}^{(i)}) - y^{(i)} \right) x_j^{(i)}$$

Ko'rib turganingizdek, bu xuddi Chiziqli Regressiyaning gradient formulasiga o'xshaydi: har bir namuna uchun bashorat xatosi ($\hat{p}^{(i)} - y^{(i)}$) hisoblanadi, $j$-xususiyat qiymatiga ko'paytiriladi va o'rtachasi olinadi. So'ngra har bir qadamda parametrlar learning rate ($\eta$) yordamida gradientning teskari yo'nalishida yangilanadi: $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta \nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta})$.

---

## 4. Qaror Chegarasi (Decision Boundary) va Threshold Pulti

Model ehtimollikni ($\hat{p}$) hisoblab bergandan keyin, yakuniy sinfni ($\hat{y} \in \{0, 1\}$) qanday tanlaydi? Odatda **0.5 (50%)** standart chegara (threshold) sifatida olinadi:

$$\hat{y} = \begin{cases} 0 & \text{agar } \hat{p} < 0.5 \text{ bo'lsa} \\ 1 & \text{agar } \hat{p} \ge 0.5 \text{ bo'lsa} \end{cases}$$

Chunki $\sigma(t) \ge 0.5$ sharti aynan $t \ge 0$ bo'lganda bajariladi. Demak, agar $\boldsymbol{\theta}^T \mathbf{x} \ge 0$ bo'lsa, model `1` deydi, aks holda `0`.

### 4.1. Chiziqli Qaror Chegarasi (Linear Decision Boundary)

Mashhur **Iris** gullari ma'lumotlar to'plamida faqat bitta xususiyat — gulbarg kengligi (`petal width`) asosida *Iris virginica* gulini aniqlashga harakat qilsak, model taxminan **1.65 sm** nuqtasida aniq chegara chizadi: kengligi 1.65 sm dan katta gullarni *Iris virginica* (`True`), kichiklarini esa boshqa tur (`False`) deb topadi.

Agar ikkita xususiyat (`petal length` va `petal width`) ishlatsak, model ikki sinf o'rtasidan $\hat{p} = 0.5$ bo'lgan **to'g'ri chiziq (tekislik)** tortadi. Bu Logistik Regressiyaning eng muhim xususiyati va ayni paytda cheklovidir: uning ichki mexanizmi chiziqli ($\boldsymbol{\theta}^T \mathbf{x}$) bo'lgani uchun **qaror chegarasi har doim to'g'ri chiziq (yoki gipertekislik)** bo'ladi. Agar ma'lumotlaringiz doira yoki yarim oy shaklida chigal aralashgan bo'lsa, oddiy Logistik Regressiya ularni ajrata olmaydi (**Underfitting**). Bunday holatda unga egri chegara chizishni o'rgatish uchun xususiyatlarga `PolynomialFeatures` (kvadrat, kub va o'zaro ko'paytma hadlar) qo'shish kerak bo'ladi.

### 4.2. Thresholdni biznes maqsadiga qarab boshqarish

Standart `0.5` chegarasi qotib qolgan qonun emas. Uni vaziyatga qarab o'zgartirish mumkin:

*   **Sietl sayohati misolida**: Agar yomg'ir ostida qolishni umuman xohlamasangiz, chegarani `0.75` yoki `0.80` ga ko'tarasiz — faqat quyosh chiqishiga juda ishonchingiz komil bo'lgandagina tog'ga chiqasiz.
*   **Tibbiyot yoki firibgarlikni aniqlashda**: Kasallikni o'tkazib yuborish (False Negative) xavfli bo'lgan holatlarda chegarani `0.30` ga tushirish orqali ko'proq bemorlarni aniqlash (Recallni oshirish) mumkin.

Scikit-Learn da buning uchun `.predict()` o'rniga `.predict_proba()` (ehtimolliklar) yoki `.decision_function()` (xom $z$ ballari) metodlaridan foydalanib, kerakli chegarani qo'lda belgilash mumkin.

---

## 5. Regularizatsiya: Overfittingni Jilovlash (L1, L2 va `C` Siri)

Agar o'quv ma'lumotlarida shovqin ko'p bo'lsa yoki xususiyatlar soni haddan tashqari ortib ketsa, Logistik Regressiya Log-Loss ni nolga tushirishga urinib, vaznlarni ($\boldsymbol{\theta}$) osmonga ko'tarib yuboradi va o'quv to'plamini yodlab oladi (**Overfitting**). Buning oldini olish uchun xarajat funksiyasiga **jarima (penalty)** qo'shiladi — bu **Regularizatsiya** deyiladi.

Quyidagi jadvalda Scikit-Learn dagi ikki asosiy regularizatsiya turi va ularning amaliy farqlari keltirilgan.

| Xususiyat | L2 Regularizatsiya (Ridge) | L1 Regularizatsiya (Lasso) |
| :--- | :--- | :--- |
| **Jarima shakli** | Vaznlar kvadratining yig'indisi ($\sum \theta_j^2$) | Vaznlar modulining yig'indisi ($\sum \lvert \theta_j \rvert$) |
| **Vaznlarga ta'siri** | Vaznlarni kichraytiradi, silliq chegara beradi, lekin nolga tushirmaydi | Keraksiz xususiyatlarning vaznini **mutlaqo 0 ga** tushirib tashlaydi |
| **Asosiy foydasi** | Standart himoya, barqaror umumlashtirish (Scikit-Learn da sukut bo'yicha yoqilgan) | **Feature Selection** (keraksiz ustunlarni avtomatik o'chirish) va siyrak (sparse) model olish |

### Scikit-Learn dagi `C` giperparametri tuzog'i!

Chiziqli modellarda (Ridge, Lasso) jarima kuchi `alpha` ($\alpha$) bilan boshqariladi: `alpha` qancha katta bo'lsa, jarima shuncha kuchli. Ammo `LogisticRegression` (xuddi SVM kabi) buning teskarisi bo'lgan **`C`** giperparametridan foydalanadi:

$$C = \frac{1}{\alpha} \quad \text{(yoki } \frac{1}{\lambda}\text{)}$$

Bu yerda `C` — jarima emas, balki modelga berilgan **erkinlik** darajasidir:

*   **Katta `C`** (masalan, `C=100`): Regularizatsiya kuchsiz, model ma'lumotlarga qattiq yopishadi (Overfitting xavfi ortadi).
*   **Kichik `C`** (masalan, `C=0.01`): Regularizatsiya kuchli, vaznlar siqiladi va model soddalashadi (Underfitting xavfi ortadi).

---

## 6. Ikki Sinfdan Ko'piga: OvR va Softmax Regressiya

Hayotda faqat ikkita sinf bo'lmaydi. Masalan, ob-havoni *Quyoshli*, *Yomg'irli* va *Qorli* deb uch toifaga ajratish yoki gullarni uch turga bo'lish kerak bo'lsa, Logistik Regressiyada ikkita asosiy strategiya ishlatiladi.

1.  **One-versus-Rest (OvR / One-vs-All)**: Agar 3 ta sinf (A, B, C) bo'lsa, algoritm 3 ta mustaqil ikkilik model quradi ("A vs B va C", "B vs A va C", "C vs A va B"). Yangi ma'lumot kelganda har uchala model o'z ehtimolligini aytadi va eng yuqori ball olgan sinf g'olib bo'ladi.
2.  **Softmax Regression (Multinomial Logistic Regression)**: Bu usul bir nechta alohida model o'rniga bitta yaxlit mexanizm quradi. Har bir $k$-sinf uchun alohida parametr vektori $\boldsymbol{\theta}^{(k)}$ yordamida ball hisoblanadi:

$$s_k(\mathbf{x}) = (\boldsymbol{\theta}^{(k)})^T \mathbf{x}$$

So'ngra barcha sinflar ballari **Softmax funksiyasi** orqali normallashtirilgan ehtimolliklarga aylantiriladi, natijada barcha $K$ ta sinf ehtimolliklarining yig'indisi har doim qat'iy `1` (100%) ga teng bo'ladi:

$$\hat{p}_k = \sigma(\mathbf{s}(\mathbf{x}))_k = \frac{\exp(s_k(\mathbf{x}))}{\sum_{j=1}^{K} \exp(s_j(\mathbf{x}))}$$

Model yakuniy qarorni eng yuqori ehtimollik bergan sinfni tanlash orqali chiqaradi ($\hat{y} = \arg\max_k \hat{p}_k$) va **Cross-Entropy** xarajat funksiyasini minimallashtirish orqali o'qitiladi:

$$J(\boldsymbol{\Theta}) = -\frac{1}{m} \sum_{i=1}^{m} \sum_{k=1}^{K} y_k^{(i)} \log\left(\hat{p}_k^{(i)}\right)$$

> **Muhim eslatma**: Softmax Regressiya bir vaqtning o'zida faqat **bitta** sinfni bashorat qiladi (o'zaro istisno qiluvchi sinflar uchun, masalan, gul turi). Agar bitta rasmda bir nechta obyekt (masalan, ham "tashqi makon", ham "kunduzi") bo'lishi mumkin bo'lsa, bitta Softmax emas, balki har bir yorliq uchun alohida ikkilik Logistik Regressiya ishlatish kerak.

Scikit-Learn da `LogisticRegression` sinfi ikkidan ortiq sinf berilganda (standart `solver="lbfgs"` bilan) avtomatik ravishda Softmax Regressiyani ishga tushiradi. Quyidagi kodda Iris gulining uchta turi uchun Softmax modeli qanday o'qitilishi ko'rsatilgan:

```python
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

iris = load_iris(as_frame=True)
X = iris.data[["petal length (cm)", "petal width (cm)"]].values
y = iris["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

softmax_reg = LogisticRegression(C=30, random_state=42)
softmax_reg.fit(X_train, y_train)

# Gulbarg uzunligi 5 sm, kengligi 2 sm bo'lgan gulni bashorat qilish
print(softmax_reg.predict([[5, 2]]))               # Natija: [2] (Iris virginica)
print(softmax_reg.predict_proba([[5, 2]]).round(2)) # Natija: [[0.0, 0.04, 0.96]]
```

---

## 7. Real Loyiha: Pima Indians Diabetes (Diabetni Bashorat Qilish)

Nazariyani amaliyot bilan mustahkamlash uchun tibbiy ma'lumotlar — **Pima Indians Diabetes** to'plami ustida diabet kasalligini bashorat qiluvchi model quramiz va uning natijalarini professional darajada tahlil qilamiz.

### 7.1. Ma'lumotlarni yuklash, bo'lish va modelni o'qitish

Ma'lumotlar to'plamida bemorlarning 8 ta tibbiy ko'rsatkichi (`pregnant`, `glucose`, `bp`, `skin`, `insulin`, `bmi`, `pedigree`, `age`) va maqsad ustuni (`label`: `0` — diabet yo'q, `1` — diabet bor) mavjud. Biz ma'lumotlarning 75% ini o'qitishga, 25% ini esa sinovga ajratamiz:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
from sklearn.metrics import classification_report

# 1. Ma'lumotlarni yuklash
col_names = ['pregnant', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'pedigree', 'age', 'label']
pima = pd.read_csv("data/pima-indians-diabetes.csv")
pima.columns = col_names

# 2. Xususiyatlar (X) va Maqsad (y) ga ajratish
X = pima.drop(columns=['label'])
y = pima.label

# 3. Train va Test to'plamlariga bo'lish (75% / 25%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=16)

# 4. Logistik Regressiya modelini yaratish va o'qitish
logreg = LogisticRegression(solver='lbfgs', max_iter=1000, random_state=16)
logreg.fit(X_train, y_train)

# 5. Test to'plamida bashorat qilish
y_pred = logreg.predict(X_test)
```

### 7.2. Confusion Matrix va Natijalarni O'qish

Tasniflash modelining haqiqiy kuchini faqat `Accuracy` bilan o'lchab bo'lmaydi. Buning uchun **Confusion Matrix (Chalkashlik matritsasi)** va **Classification Report** ni ko'ramiz:

```python
cnf_matrix = metrics.confusion_matrix(y_test, y_pred)
print(cnf_matrix)
# Chiqish:
# [[116   9]
#  [ 25  42]]

# Heatmap orqali vizualizatsiya
class_names = [0, 1]
fig, ax = plt.subplots()
tick_marks = np.arange(len(class_names))
plt.xticks(tick_marks, class_names)
plt.yticks(tick_marks, class_names)
sns.heatmap(pd.DataFrame(cnf_matrix), annot=True, cmap='YlGnBu', fmt='g')
ax.xaxis.set_label_position('top')
plt.tight_layout()
plt.title('Confusion matrix', y=1.1)
plt.ylabel('Actual label')
plt.xlabel('Predicted label')
plt.show()

# To'liq hisobot
target_names = ['without diabetes', 'with diabetes']
print(classification_report(y_test, y_pred, target_names=target_names))
```

Jami 192 ta test bemoridan olingan natijalarni (`classification_report`) chuqur tahlil qilamiz. Quyidagi jadvalda modelning har bir sinf bo'yicha ko'rsatkichlari jamlangan.

| Sinf | Precision | Recall | F1-score | Support (Soni) |
| :--- | :--- | :--- | :--- | :--- |
| **without diabetes (0)** | `0.82` | `0.93` | `0.87` | `125` |
| **with diabetes (1)** | `0.82` | `0.63` | `0.71` | `67` |
| **Umumiy Accuracy** | — | — | `0.82` | `192` |

Ushbu ko'rsatkichlar Confusion Matrix dagi raqamlardan qanday kelib chiqqanini qadam-baqadam tekshiramiz (`1`-sinf, ya'ni `with diabetes` misolida: $TP = 42$, $FP = 9$, $FN = 25$, $TN = 116$):

$$\text{Precision} = \frac{TP}{TP + FP} = \frac{42}{42 + 9} = \frac{42}{51} \approx 0.82$$

$$\text{Recall} = \frac{TP}{TP + FN} = \frac{42}{42 + 25} = \frac{42}{67} \approx 0.63$$

$$F_1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = 2 \times \frac{0.82 \times 0.63}{0.82 + 0.63} \approx 0.71$$

Bu raqamlar bizga nimani aytmoqda?

*   **True Negatives (`116`) va True Positives (`42`)**: Model 116 ta sog'lom va 42 ta diabetli bemorni to'g'ri topgan.
*   **False Positives (`9`)**: 9 ta sog'lom odamga xato ravishda "diabet bor" degan (I tur xato).
*   **False Negatives (`25`)**: 25 ta haqiqiy diabetli bemorni model "sog'lom" deb o'tkazib yuborgan (II tur xato). Shuning uchun `with diabetes` sinfida **Recall = 0.63** (63%), ya'ni haqiqiy kasallarning 37% i aniqlanmay qolgan! Tibbiy loyihada bu juda muhim signal: muhandis sifatida biz thresholdni pasaytirish yoki xususiyatlarni masshtablash (`StandardScaler`) orqali bu Recall ko'rsatkichini oshirishimiz kerak bo'ladi.

---

## 8. Intervyu va Production Oltin Qoidalari

Real loyihalarda va texnik intervyularda sizdan faqat `logreg.fit()` yozish emas, balki modelni buzib qo'yadigan yashirin tuzoqlarni bilishingiz talab qilinadi.

### 8.1. Feature Scaling va Data Leakage (Ma'lumot sizib chiqishi)

Logistik Regressiya Gradient Descent (yoki L-BFGS) va L1/L2 regularizatsiyasidan foydalangani uchun **xususiyatlar masshtabiga (Feature Scaling) sezgir**. Agar bitta ustun `0–10` oralig'ida, ikkinchisi `0–100,000` oralig'ida bo'lsa, xarajat funksiyasi cho'zilgan ellips shaklini oladi va optimizatsiya juda sekinlashadi yoki regularizatsiya adolatsiz ishlaydi.

**Oltin Qoida (Data Leakage dan saqlanish)**: Hech qachon `StandardScaler().fit_transform(X)` ni Train va Test ga bo'lishdan *oldin* butun dataga qo'llamang! Aks holda test ma'lumotlarining o'rtacha qiymati va dispersiyasi o'quv jarayoniga sizib kiradi (**Data Leakage**). Har doim avval `train_test_split` qiling, so'ngra `Pipeline` ishlating:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Xavfsiz va professional production zanjiri
pipe = make_pipeline(
    StandardScaler(),
    LogisticRegression(solver='lbfgs', max_iter=1000, C=1.0, random_state=42)
)
pipe.fit(X_train, y_train)
```

### 8.2. ROC-AUC vs PR-AUC: Qaysi birini tanlash kerak?

Nomutanosib (Imbalanced) ma'lumotlarda — masalan, bankdagi 1,000,000 ta tranzaksiyaning atigi 10 tasi firibgarlik bo'lsa — `Accuracy` 99.99% chiqib sizni aldaydi (bunday holatda hatto barchani "normal" deb aytadigan `DummyClassifier` ham yuqori accuracy beradi). Bunday vaziyatda quyidagi ikki egri chiziqdan foydalaniladi:

*   **ROC-AUC**: Turli thresholdlarda True Positive Rate (Recall) va False Positive Rate o'zgarishini ko'rsatadi. `AUC = 0.5` — tanga tashlash (tasodif), `AUC > 0.80` — yaxshi, `AUC > 0.90` — a'lo natija, `AUC = 1.0` esa odatda Data Leakage belgisi.
*   **PR-AUC (Precision-Recall AUC)**: Agar musbat sinf (firibgarlik, kamyob kasallik) **juda kam** uchrasa yoki False Positive lar siz uchun juda qimmatga tushsa, **PR-AUC** dan foydalaning! Chunki ROC-AUC dagi juda katta True Negative lar soni modelni aslidan yaxshiroq ko'rsatib aldamchi nekbinlik berishi mumkin, PR-AUC esa True Negative larga umuman qaramaydi.

### 8.3. Intervyuda Eng Ko'p Beriladigan 6 ta Savol va Qisqa Javoblar

Intervyu oldidan bilimingizni mustahkamlash uchun quyidagi klassik savollarga tayyor turing.

1.  **Logistik Regressiyada Gradient Descent lokal minimumga tushib qolishi mumkinmi?**
    Yo'q. Log-Loss funksiyasi qavariq (convex) bo'lgani uchun unda faqat bitta global minimum mavjud (agar learning rate juda katta bo'lmasa, algoritm albatta unga yetib boradi).
2.  **Nega MSE o'rniga Log-Loss ishlatiladi?**
    Sigmoid bilan birlashganda MSE qavariq bo'lmagan (non-convex) notekis grafik hosil qiladi va Gradient Descent lokal minimumlarda tiqilib qoladi. Log-Loss esa qavariq va ishonchsiz/mag'rur xatolarni kuchli jazolaydi.
3.  **Scikit-Learn dagi `C` parametri nima va `C` ni oshirsak nima bo'ladi?**
    `C` regularizatsiya kuchining teskarisi ($1/\alpha$). `C` ni oshirish regularizatsiyani kamaytiradi (model erkinlashadi va overfittingga moyil bo'ladi); `C` ni kamaytirish esa regularizatsiyani kuchaytiradi.
4.  **Logistik Regressiya chiziqli bo'lmagan (non-linear) ma'lumotlarni ajrata oladimi?**
    Asl ko'rinishida yo'q, chunki uning qaror chegarasi doim chiziqli. Ammo `PolynomialFeatures` orqali xususiyatlarning darajalari va kombinatsiyalarini qo'shsak, u egri chegaralar ham chiza oladi.
5.  **Perceptron bilan Logistik Regressiyaning asosiy farqi nimada?**
    Ikkalasi ham chiziqli klassifikator ($\mathbf{w}^T \mathbf{x} + b$), ammo Perceptron step funksiyadan foydalanadi va ehtimollik qaytarmaydi hamda sukut bo'yicha regularizatsiya ishlatmaydi. Logistik Regressiya esa Sigmoid orqali aniq ehtimollik beradi va yaxshiroq umumlashtiradi.
6.  **Ikkita mustaqil yorliqni (masalan, rasm "tashqi/ichki" VA "kunduzi/kechasi" ekanligini) bashorat qilish uchun Softmax ishlatamizmi?**
    Yo'q. Softmax o'zaro istisno qiluvchi sinflar uchun (ehtimollar yig'indisi = 1). Bu holatda ikkita alohida ikkilik Logistik Regressiya modeli qurish kerak.
