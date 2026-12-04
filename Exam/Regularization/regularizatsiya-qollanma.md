# Mashinali O'rganishda Regulyarizatsiya Bo'yicha Mukammal Qo'llanma

Mashinali o'rganish (Machine Learning) olamida eng ko'p uchraydigan va muhandislarning eng katta bosh og'rig'iga aylanadigan muammo bu — **Overfitting** (qayta moslashish yoki haddan tashqari yodlab olish) hisoblanadi. Model o'quv ma'lumotlaridagi barcha qonuniyatlarni, hatto tasodifiy shovqinlarni ham yodlab oladi-da, yangi, ilgari ko'rmagan ma'lumotlar kelganda ojiz qolib, mutlaqo noto'g'ri bashoratlar bera boshlaydi. 

Ushbu qo'llanmaning maqsadi — modelning bu "injiqligi"ni jilovlovchi eng asosiy vosita bo'lmish **Regulyarizatsiya** (Regularization) tushunchasini matematik formulalardan tortib amaliy dasturlash kodlarigacha eng sodda, qiziqarli va tizimli shaklda tushuntirib berishdir.

---

## 1. Regulyarizatsiya Nima va Nega U Bizga Kerak?

Mashinali o'rganish algoritmining asosiy maqsadi o'quv to'plamini (training set) shunchaki yodlab olish emas, balki undagi asosiy qonuniyatlarni anglab, kelajakdagi test ma'lumotlarida ham aniq ishlay olish (Generalization) qobiliyatiga ega bo'lishdir.

### Erkinlik Darajalari va Overfitting Muammosi

Chiziqli modelni ko'z oldimizga keltiraylik:

$$y = \theta_0 + \theta_1 x_1$$

Bu modelda ikkita parametr mavjud: siljish (intercept) $\theta_0$ va qiyalik (slope) $\theta_1$. Demak, algoritmda ma'lumotlarga moslashish uchun 2 ta **erkinlik darajasi** (degrees of freedom) bor. Agar biz $\theta_1 = 0$ deb qat'iy cheklov qo'ysak, modelda faqat 1 ta erkinlik darajasi qoladi va u ma'lumotlarning o'rtacha qiymatidan o'tuvchi gorizontal to'g'ri chiziqqa aylanadi — bu haddan tashqari sodda model (Underfitting).

Agar biz ko'phadli (polynomial) model tuzsak va darajani 10 yoki 30 ga oshirib yuborsak, erkinlik darajalari keskin ko'payib ketadi. Natijada chiziq o'quv to'plamidagi har bir tasodifiy nuqtaga tushish uchun ilon izi bo'lib to'lqinlanadi. 

> **Regulyarizatsiya** — bu modelning erkinlik darajalarini sun'iy ravishda cheklash, uning vaznlarini (parametrlari qiymatini) imkon qadar kichik ushlab turish orqali Overfitting xavfini kamaytiruvchi usullar majmuasidir. U xuddi modelga beriladigan "vaksina" kabi uning xatolarini jilovlaydi.

### Bias-Variance Murosa Qonuni (Trade-off)

Modelning umumiy xatoligi (Generalization error) uchta asosiy komponentdan tashkil topadi:

1. **Bias (Siljish / Noaniqlik)**: Noto'g'ri taxminlar tufayli yuzaga keladi. Masalan, ma'lumotlar aslida egri chiziqli (parabola) bo'lsa-yu, biz oddiy to'g'ri chiziq chizsak, model yuqori biasga ega bo'ladi va o'rgana olmaydi (Underfitting).
2. **Variance (Dispersiya / O'zgaruvchanlik)**: Modelning o'quv ma'lumotlaridagi kichik tebranishlarga haddan tashqari sezgirligi. Yuqori darajali ko'phadlar yuqori variancega ega bo'lib, o'quv to'plamida nol xatolik ko'rsatishi, ammo yangi test ma'lumotlarida butunlay qulashi mumkin (Overfitting).
3. **Irreducible error (Qisqartirib bo'lmaydigan xatolik)**: Ma'lumotlardagi tabiiy shovqin va o'lchov xatoliklari.

Regulyarizatsiya modelning varianceni keskin pasaytiradi, buning evaziga ozgina bias qo'shiladi. Bizning maqsadimiz — ikkisi o'rtasidagi eng mukammal muvozanatni topishdir.

---

## 2. Oltin Qoida: Nima Uchun Standartlashtirish (Scaling) Majburiy?

Regulyarizatsiya formulalarini ko'rishdan oldin barcha data scientistlar amal qilishi shart bo'lgan eng muhim qoidani bilib olishimiz lozim: **Regulyarizatsiyadan oldin barcha ustunlarni (feature) bir xil masshtabga keltirish (masalan, StandardScaler orqali) shart!**

Nima uchun? Chunki regulyarizatsiya algoritmi har bir ustunning vazniga ($\theta$ yoki $\beta$) bir xil miqdorda bosim (jarima) o'tkazadi. 

Tasavvur qiling, bizda uy narxini aniqlash modeli bor:
- $x_1$ — uyning markazgacha bo'lgan masofasi (metrlarda: 5 000 m, 10 000 m).
- $x_2$ — xonalar soni (donalarda: 2, 3, 4).

Model bashorat qilayotganda, $x_1$ ning qiymati juda katta bo'lgani sababli, uning oldidagi koeffitsiyent $\theta_1$ juda kichik son bo'ladi (masalan, 0.0001). Aksincha, $x_2$ kichik son bo'lgani uchun uning koeffitsiyenti $\theta_2$ katta son bo'ladi (masalan, 10 000).

Agar biz ularni standartlashtirmasdan jarima qo'llasak, algoritm sun'iy ravishda $\theta_2$ ni "katta jinoyatchi" deb o'ylab, xonalar sonining vaznini asossiz ravishda ezib tashlaydi, vaholanki xonalar soni uy narxi uchun eng muhim omil bo'lishi mumkin! Shuning uchun ham barcha ustunlar o'rtacha qiymati 0 va standart og'ishi 1 bo'lgan yagona masshtabga keltirilishi shart.

---

## 3. Ridge Regression ($L_2$ Penalty — Tizma Regressiyasi)

Ridge Regression — bu o'zimiz bilgan oddiy chiziqli regressiya bo'lib, uning yo'qotish funksiyasiga (Cost Function) maxsus **$L_2$ jarima** qo'shilgan versiyasidir. Statistikada bu usul **Tikhonov regulyarizatsiyasi** deb ham ataladi.

### Matematik Falsafasi va Formulalar

Oddiy Chiziqli Regressiyada biz faqat O'rtacha Kvadratik Xatolikni (MSE) minimallashtirishga intilamiz:

$$\text{MSE}(\theta) = \frac{1}{m} \sum_{i=1}^{m} \left( \theta^T x^{(i)} - y^{(i)} \right)^2$$

Ridge Regressionda esa yo'qotish funksiyasiga vaznlarning kvadratlari yig'indisi jarima sifatida qo'shiladi:

$$J(\theta) = \text{MSE}(\theta) + \frac{\alpha}{m} \sum_{i=1}^{n} \theta_i^2$$

Yoki umumiy statistik adabiyotlarda (jumladan $\beta$ belgilanishida):

$$J(\beta) = \text{MSE} + \lambda \sum_{j=1}^{n} \beta_j^2$$

Formulaga e'tibor bering:
1. Jarima yig'indisi $i=1$ dan boshlanadi, ya'ni **siljish parametri ($\theta_0$ yoki bias/intercept) jazolanmaydi**.
2. Vaznlar vektori $w = (\theta_1, \dots, \theta_n)$ bo'lsa, jarima qismi $\alpha \frac{\|w\|_2^2}{m}$ ga teng, bu yerda $\|w\|_2$ — bu $L_2$ normadir (evklid masofasi).
3. $\alpha$ (yoki $\lambda$) — regulyarizatsiya kuchini belgilovchi giperparametr.

### Analitik Yechim (Normal Equation)

Ridge Regression uchun yopiq shakldagi (closed-form) analitik yechim mavjud:

$$\hat{\theta} = \left( X^T X + \alpha A \right)^{-1} X^T y$$

Bu yerda $A$ — bu o'lchami $(n+1) \times (n+1)$ bo'lgan birlik matritsa ($I$), faqat eng yuqori chap burchagidagi elementi 0 ga teng (chunki $\theta_0$ jazolanmaydi). Bu yechim hatto $X^T X$ matritsasi teskarilanmas (singular) bo'lgan holatlarda ham yechim topish imkonini beradi.

### Ridge ning O'ziga Xos Xususiyatlari

- **Vaznlarni kichraytiradi, ammo hech qachon mutlaq nolga tenglashtirmaydi**: Ridge barcha ustunlarning vaznini nolga qarab tortadi, lekin ularni butunlay o'chirib yubormaydi (masalan, 0.00001 bo'lib qoladi). Geometrik nuqtai nazardan, kvadratlar funksiyasi ($L_2$) silliq aylana/shar shakliga ega bo'lib, xatolik ellipsi bilan to'qnashganda koordinata o'qlariga (nol nuqtalariga) burchak hosil qilib qadalmaydi.
- **Multicollinearity (Kollektiv bog'liqlik) dori-darmoni**: Agar ma'lumotlar to'plamida bir-birini takrorlovchi egizak ustunlar bo'lsa (masalan, maydon kvadrat metrda va kvadrat futda), oddiy regressiya dovdirab qoladi. Ridge esa ikkala ustunga ham adolatli tarzda kichraytirilgan bir xil vazn berib, modelni nihoyatda barqaror qiladi.

### Amaliy Kod (Scikit-Learn)

Ridge regressiyasini tahliliy Cholesky usuli bilan yoki Gradient Descent yordamida ishlatish mumkin:

```python
import numpy as np
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# 1. Sun'iy ma'lumotlar
np.random.seed(42)
m = 50
X = 3 * np.random.rand(m, 1)
y = 1 + 0.5 * X + np.random.randn(m, 1) / 1.5

# 2. Pipeline orqali masshtablash va Cholesky yechimi
ridge_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=1.0, solver="cholesky", random_state=42))
])
ridge_pipe.fit(X, y)
print("Cholesky bashorati:", ridge_pipe.predict([[1.5]]))

# 3. Stokastik Gradient Tushishi (SGDRegressor) orqali L2 jarima
# Diqqat: SGDRegressor da alpha parametriga m ga bo'linmagan qiymat uzatiladi
sgd_ridge = Pipeline([
    ("scaler", StandardScaler()),
    ("sgd", SGDRegressor(penalty="l2", alpha=0.1 / m, max_iter=1000, tol=1e-3, random_state=42))
])
sgd_ridge.fit(X, y.ravel())
print("SGD L2 koeffitsiyenti:", sgd_ridge.named_steps["sgd"].coef_)
```

---

## 4. Lasso Regression ($L_1$ Penalty — Saralovchi Sehrgar)

Lasso so'zi inglizcha **Least Absolute Shrinkage and Selection Operator** so'zlarining qisqartmasidan olingan. U jarimani mutlaqo boshqa tamoyil asosida amalga oshiradi va uning eng katta kuchi — avtomatik tarzda eng muhim ustunlarni tanlab olishidadir.

### Matematik Falsafasi va Formulalar

Lasso yo'qotish funksiyasiga vaznlarning kvadratini emas, balki ularning **absolyut (modul) qiymatini** qo'shadi:

$$J(\theta) = \text{MSE}(\theta) + 2\alpha \sum_{i=1}^{n} |\theta_i|$$

Yoki:

$$J(\beta) = \text{MSE} + \lambda \sum_{j=1}^{n} |\beta_j|$$

Bu yerda har bir $\theta_i$ ning moduli olinadi. 

### Subgradient Tushunchasi

Modul funksiyasi ($|x|$) $x = 0$ nuqtasida silliq emas, ya'ni uning $0$ nuqtasida odatiy hosilasi mavjud emas. Shuning uchun optimizatsiyada oddiy gradient o'rniga **subgradient** (subgradient vector) ishlatiladi:

$$g(\theta, J) = \nabla_{\theta} \text{MSE}(\theta) + 2\alpha \begin{pmatrix} \text{sign}(\theta_1) \\ \text{sign}(\theta_2) \\ \vdots \\ \text{sign}(\theta_n) \end{pmatrix}$$

Bu yerda signum funksiyasi quyidagicha aniqlanadi:
- $\theta_i < 0$ bo'lsa, $\text{sign}(\theta_i) = -1$
- $\theta_i = 0$ bo'lsa, $\text{sign}(\theta_i) = 0$
- $\theta_i > 0$ bo'lsa, $\text{sign}(\theta_i) = +1$

### Lasso ning Mo'jizasi: Nega Aynan Nolga Tenglashtiradi?

Bu ko'plab texnik intervyularda beriladigan mashhur savol: *Nima uchun $L_1$ vaznlarni aynan 0 qilib tashlaydi, $L_2$ esa faqat 0 ga yaqinlashtiradi?*

Javob — **jarima sohasining geometrik shaklida** yashiringan:
- **$L_2$ konturi (Ridge)**: $\theta_1^2 + \theta_2^2 \le C$ formulasi 2D fazoda markazi nolda bo'lgan **aylana (doira)** hosil qiladi. MSE funksiyasining ellips to'lqinlari bu aylana bilan to'qnashganda, doiraning silliqligi tufayli uchrashuv nuqtasi deyarli hech qachon koordinata o'qlari ustiga tushmaydi. Natijada $\theta_1$ ham, $\theta_2$ ham nol bo'lmaydi.
- **$L_1$ konturi (Lasso)**: $|\theta_1| + |\theta_2| \le C$ formulasi esa uchlari o'tkir bo'lgan **romb (olmos / diamond)** shaklini hosil qiladi. Eng muhimi, rombning uchlari (o'tkir burchaklari) to'g'ridan-to'g'ri koordinata o'qlarining ustida yotadi! MSE ellipsi romb bilan to'qnashganda, eng birinchi bo'lib rombning o'tkir uchiga urilish ehtimoli juda yuqori bo'ladi. Koordinata o'qidagi har qanday nuqtada esa boshqa parametrning qiymati **aynan 0** ga teng bo'ladi.

Shu sababli Lasso modeli ahamiyatsiz yoki shovqinli ustunlarning vaznini aynan **0.000000** qilib tashlaydi. Bu esa o'rnatilgan **Avtomatik Xususiyatlarni Tanlash (Automatic Feature Selection)** deyiladi. 500 ta ustun bilan kirsangiz, Lasso ulardan eng muhim 10-15 tasini qoldirib, qolganlarini yo'q qilib, yengil va tushunarli model (sparse model) hosil qiladi.

### Amaliy Kod (Scikit-Learn)

```python
from sklearn.linear_model import Lasso, SGDRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Lasso modeli
lasso_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("lasso", Lasso(alpha=0.1, random_state=42))
])
lasso_pipe.fit(X, y)

print("Lasso koeffitsiyentlari:", lasso_pipe.named_steps["lasso"].coef_)
print("Lasso bashorati:", lasso_pipe.predict([[1.5]]))

# SGDRegressor orqali L1 jarima
sgd_lasso = Pipeline([
    ("scaler", StandardScaler()),
    ("sgd", SGDRegressor(penalty="l1", alpha=0.1, max_iter=1000, random_state=42))
])
sgd_lasso.fit(X, y.ravel())
print("SGD L1 koeffitsiyenti:", sgd_lasso.named_steps["sgd"].coef_)
```

---

## 5. Elastic Net ($L_1 + L_2$ — Oltin O'rtacha)

Ridge ham, Lasso ham ajoyib, biroq ularning o'ziga yarasha kamchiliklari bor:
- Ridge barcha ustunlarni saqlab qoladi (xotirani band qiladi, model og'ir bo'lib qoladi).
- Lasso esa korrelyatsiyalangan (egizak) ustunlar duch kelganda ulardan birini tavakkaliga tanlab, ikkinchisini o'chirib yuboradi, bu esa model barqarorligiga putur yetkazishi mumkin. Shuningdek, ustunlar soni qatorlar sonidan ko'p bo'lganda ($n > m$) Lasso ko'pi bilan $m$ ta ustunni tanlay oladi.

### Matematik Formulalar va Mix Ratio ($r$)

Muhandislar bu ikki kuchni birlashtirib, **Elastic Net** deb nomlangan gibrid yondashuvni yaratishdi. Uning yo'qotish funksiyasi:

$$J(\theta) = \text{MSE}(\theta) + r \cdot 2\alpha \sum_{i=1}^{n} |\theta_i| + (1 - r) \frac{\alpha}{m} \sum_{i=1}^{n} \theta_i^2$$

Yoki:

$$J(\beta) = \text{MSE} + r \lambda \sum_{j=1}^{n} |\beta_j| + \frac{1 - r}{2} \lambda \sum_{j=1}^{n} \beta_j^2$$

Bu yerda $r$ ($0 \le r \le 1$) — aralashish nisbati (**mix ratio** yoki Scikit-Learn da `l1_ratio`):
- $r = 1$ bo'lsa: Model 100% Lasso ga aylanadi.
- $r = 0$ bo'lsa: Model 100% Ridge ga aylanadi.
- $r = 0.5$ bo'lsa: Ikkala jarima teng taqsimlanadi.

Elastic Net bir vaqtning o'zida ham keraksiz ustunlarni 0 ga tenglashtirib tozalaydi, ham o'zaro bog'liq muhim ustunlar o'rtasida barqarorlikni saqlab qoladi.

```python
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

elastic_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("elastic_net", ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42))
])
elastic_pipe.fit(X, y)

print("Elastic Net koeffitsiyenti:", elastic_pipe.named_steps["elastic_net"].coef_)
print("Elastic Net bashorati:", elastic_pipe.predict([[1.5]]))
```

---

## 6. Giperparametrlarni Boshqarish: $\alpha$ va $C$ Pultlari

Regulyarizatsiyada jarima kuchini sozlash hal qiluvchi ahamiyatga ega.

### Regressiyada $\alpha$ (yoki $\lambda$) Giperparametri

Formulalardagi $\alpha$ (yoki $\lambda$) — bu jazo qattiqligini boshqaruvchi asosiy "buragich":
- **$\alpha = 0$**: Jarima mutlaqo o'chirilgan. Model oddiy Ordinary Least Squares (OLS) ga qaytadi. Agar model murakkab bo'lsa, **Overfitting** avj oladi.
- **$\alpha \to \infty$ (juda katta bo'lsa)**: Jarima shu qadar kuchli bo'ladiki, barcha vaznlar nolga aylanadi. Model shunchaki ma'lumotlarning o'rtacha qiymatini (intercept $\theta_0$) ko'rsatuvchi gorizontal tekis chiziq bo'lib qoladi. Bu esa **Underfitting** (modelning haddan tashqari aqlsizlanishi) deyiladi.

### Klassifikatsiyada $C$ Giperparametri (Logistic Regression va SVM)

Scikit-Learn kutubxonasida Logistik Regressiya (`LogisticRegression`) va Qo'llab-quvvatlovchi Vektorlar Mashinasida (`SVC`, `LinearSVC`) jarima pulti $\alpha$ emas, balki uning teskarisi bo'lgan **$C$** parametri orqali boshqariladi:

$$C \propto \frac{1}{\alpha}$$

- **$C$ katta bo'lsa (masalan, $C = 100$)**: Modelga ko'p erkinlik beriladi, jarima kam bo'ladi. Chegara o'quv ma'lumotlariga qattiq moslashadi (Overfitting xavfi).
- **$C$ kichik bo'lsa (masalan, $C = 0.01$)**: Qattiq jarima qo'llaniladi, model cheklovlarga uchraydi, chegara silliqlashadi (Underfitting xavfi kamayadi).

---

## 7. Early Stopping — "Go'zal Bepul Tushlik"

Regulyarizatsiya faqat yo'qotish funksiyasiga jarima qo'shish bilan cheklanmaydi. Gradient Descent kabi iterativ algoritmlar uchun mutlaqo o'zgacha va o'ta samarali regulyarizatsiya usuli mavjud — bu **Early Stopping** (erta to'xtatish).

### Asosiy G'oya

Modelni epoxalar (epochs) davomida o'qitib borganimiz sari, uning o'quv to'plamidagi xatoligi (Training RMSE) doimiy ravishda pasayib boraveradi. Biroq validatsiya to'plamidagi xatolik (Validation RMSE) ma'lum bir nuqtagacha pasayadi-da, model yodlab olishni boshlagach, qaytadan ko'tarila boshlaydi.

Early Stopping g'oyasi oddiy: **Validatsiya xatoligi o'zining eng minimal qiymatiga yetgan zahoti o'qitish jarayonini to'xtatish!** Chuqur o'rganish kashfiyotchilaridan biri Geoffrey Hinton buni haqli ravishda "go'zal bepul tushlik" (beautiful free lunch) deb atagan.

### Scikit-Learn Amaliyoti (SGDRegressor va partial_fit)

```python
import numpy as np
from copy import deepcopy
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error

# 1. Parabola ma'lumotlari yaratish
np.random.seed(42)
m = 100
X = 6 * np.random.rand(m, 1) - 3
y = 2 + X + 0.5 * X**2 + np.random.randn(m, 1)

# Train va Validation ga ajratamiz
X_train, y_train = X[:m // 2], y[:m // 2, 0]
X_valid, y_valid = X[m // 2:], y[m // 2:, 0]

# 2. 90-darajali ko'phad va standartlashtirish
prep = make_pipeline(
    PolynomialFeatures(degree=90, include_bias=False),
    StandardScaler()
)
X_train_prep = prep.fit_transform(X_train)
X_valid_prep = prep.transform(X_valid)

# 3. Early Stopping mexanizmi
sgd_reg = SGDRegressor(penalty=None, eta0=0.002, random_state=42)
n_epochs = 500
best_valid_rmse = float("inf")
best_model = None

for epoch in range(n_epochs):
    sgd_reg.partial_fit(X_train_prep, y_train)
    y_valid_pred = sgd_reg.predict(X_valid_prep)
    val_rmse = mean_squared_error(y_valid, y_valid_pred, squared=False)
    
    if val_rmse < best_valid_rmse:
        best_valid_rmse = val_rmse
        best_model = deepcopy(sgd_reg)

print(f"Eng yaxshi validatsiya RMSE: {best_valid_rmse:.4f}")
```

---

## 8. Qaror Daraxtlari va Ansambllarda Regulyarizatsiya

Qaror daraxtlari (Decision Trees) parametrik bo'lmagan modellar bo'lib, ular o'quv ma'lumotlariga deyarli cheklovlarsiz moslasha oladi. Agar ularning erkinligi cheklanmasa, ular bitta ma'lumot qolgunicha shoxlanib, chuqur overfit holatiga tushadi.

Daraxtlarda regulyarizatsiya maxsus giperparametrlar orqali amalga oshiriladi:
- `max_depth` (Maksimal chuqurlik): Daraxtning qavatlar sonini cheklash.
- `min_samples_leaf` (Bargdagi minimal namunalar): Barg tugunida bo'lishi kerak bo'lgan minimal namunalar sonini oshirish modelni yaxshi regulyarizatsiya qiladi.
- `min_samples_split`: Tugunni bo'lish uchun talab qilinadigan namunalar soni.

Gradient Boosting modellarida esa `learning_rate` giperparametri **shrinkage** deb ataluvchi regulyarizatsiya vazifasini bajaradi: pastroq o'rganish tezligi (masalan, 0.05) har bir daraxtning hissasini kamaytirib, ansamblning umumlashtirish qobiliyatini yaxshilaydi.

---

## 9. Chuqur O'rganishda (Deep Learning) Regulyarizatsiya

Chuqur neyron tarmoqlar yuz minglab, hatto millionlab parametrlarga ega bo'lgani sababli, ularda Overfitting xavfi bir necha barobar yuqori bo'ladi.

### $L_1$ va $L_2$ Og'irliklarni Regulyarizatsiyalash

Keras qatlamlarida to'g'ridan-to'g'ri `kernel_regularizer` orqali $L_1$ yoki $L_2$ jarimalarini qo'shish mumkin:

```python
import tensorflow as tf

layer = tf.keras.layers.Dense(
    100, 
    activation="relu",
    kernel_initializer="he_normal",
    kernel_regularizer=tf.keras.regularizers.l2(0.01)
)
```

> **Muhim eslatma (AdamW siri)**: Oddiy Stokastik Gradient Tushishida (SGD) $L_2$ regulyarizatsiyasi vaznlarni so'ndirish (Weight Decay) bilan matematik jihatdan bir xil hisoblanadi. Ammo Adam optimizatori ishlatilganda, an'anaviy $L_2$ yaxshi ishlamaydi. Shuning uchun zamonaviy arxitekturalarda Adam bilan birgalikda to'g'ridan-to'g'ri **AdamW** optimizatori ishlatiladi.

### Dropout — Neyronlarning Jamoaviy Chidamliligi

Dropout — 2012-yilda Geoffrey Hinton va uning jamoasi tomonidan taklif qilingan eng mashhur va inqilobiy regulyarizatsiya usulidir.

- **Ishlash mexanizmi**: O'qitishning har bir qadamida (training step) chiqish qatlamidan tashqari barcha neyronlar ma'lum bir $p$ ehtimollik (dropout rate, odatda 10% dan 50% gacha) bilan vaqtincha "o'chiriladi" (nolga tenglashtiriladi).
- **Intuitsiya**: Biror tashkilotda har kuni xodimlarning 30 foizi tasodifiy ravishda ishga kelmasa, qolgan xodimlar bitta odamga tayanib qolmasdan barcha ishlarni birgalikda bajarishga majbur bo'ladi. Neyronlar ham xuddi shunday: ular bir-birining xatosiga moslashib qolmaydi (co-adaptation yo'qoladi), har bir neyron mustaqil ravishda foydali belgilarni ajratishni o'rganadi.
- **Ensemble effekti**: $N$ ta neyron bo'lsa, har bir qadamda $2^N$ xil turli neyron tarmoqlaridan biri tanlanadi. 10 000 ta qadamda biz aslida 10 000 ta har xil kichik tarmoqni o'qitib, ularning o'rtachasini olgan bo'lamiz!
- **Test vaqtidagi holat**: Model sinovdan o'tayotganda dropout o'chiriladi. Faqatgina o'qitish vaqtida faol qolgan neyronlar soni kam bo'lgani sababli, qatlam vaznlari keep probability ($1-p$) ga bo'linadi.

```python
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=[28, 28]),
    tf.keras.layers.Dropout(rate=0.2),
    tf.keras.layers.Dense(100, activation="relu", kernel_initializer="he_normal"),
    tf.keras.layers.Dropout(rate=0.2),
    tf.keras.layers.Dense(10, activation="softmax")
])
```

### Monte Carlo (MC) Dropout

2016-yilda Yarin Gal va Zoubin Ghahramani Dropout orqali modelning noaniqligini (uncertainty) o'lchash mumkinligini ko'rsatishdi. Test vaqtida ham dropoutni yoqib qo'yib, bitta namuna uchun masalan 100 marta bashorat olsak va ularning o'rtachasini hisoblasak, model ancha barqaror va ishonchli natija beradi:

```python
# MC Dropout orqali 100 ta bashoratning o'rtachasini olish
y_probas = np.stack([model(X_test, training=True) for _ in range(100)])
y_proba_mean = y_probas.mean(axis=0)
```

---

## 10. Algoritmlarni Qiyoslash va Amaliy Tanlov Matritsasi

Qaysi vaziyatda qaysi regulyarizatsiya usulini tanlash kerakligini bilish har bir mutaxassis uchun muhim amaliy ko'nikmadir.

| Usul | Jarima turi | Xususiyatlarni tanlash (Feature Selection) | Multicollinearity bilan ishlash | Asosiy qo'llanish sohasi |
| :--- | :--- | :--- | :--- | :--- |
| **Oddiy Chiziqli Regressiya** | Yo'q | Yo'q | Ojiz (Singular matritsa) | Faqat belgilar soni juda oz va overfit bo'lmaganda |
| **Ridge Regression** | $L_2$ (Kvadrat) | Yo'q (Vaznlarni 0 ga yaqinlashtiradi) | A'lo darajada | Standart regressiya uchun eng yaxshi boshlang'ich tanlov |
| **Lasso Regression** | $L_1$ (Modul) | Ha (Vaznlarni aynan 0 qiladi) | Qoniqarsiz (Bittasini tavakkal tanlaydi) | Ko'p keraksiz ustunlar bo'lganda, tushunarli model kerak bo'lsa |
| **Elastic Net** | $L_1 + L_2$ | Ha (Nisbatga qarab) | A'lo darajada | Ustunlar soni qatorlardan ko'p ($n > m$) yoki ustunlar o'zaro bog'liq bo'lsa |
| **Early Stopping** | Qadamlar chegarasi | Yo'q | Taalluqli emas | Gradient Descent, Neyron tarmoqlar va Boosting modellar |
| **Dropout** | Stoxastik o'chirish | Yo'q | A'lo darajada | Chuqur neyron tarmoqlar (DNN, CNN) |

### Tezkor Xulosalar:
1. **Hech qachon regulyarizatsiyasiz oddiy regressiyani ishlatmang**: Ozgina bo'lsa ham regulyarizatsiya qo'shish deyarli har doim model sifatini oshiradi.
2. **Standart holatda Ridge dan boshlang**: Agar xususiyatlar haqida aniq tasavvur bo'lmasa, Ridge eng ishonchli himoyadir.
3. **Ustunlar juda ko'p va tushuntirish kerak bo'lsa Lasso ni oling**: Mijoz sizdan "eng muhim 5 ta omilni ko'rsat" desa, Lasso tengsiz yordamchidir.
4. **Agar ustunlar soni ma'lumotlar sonidan ko'p bo'lsa ($n > m$), Elastic Net ni tanlang**.

---

## 11. Real Texnik Intervyu Savollari (Top Tech Savollari)

Yetakchi kompaniyalar (Epam, Yandex va xalqaro texnologik markazlar) texnik suhbatlarida regulyarizatsiya bo'yicha aynan quyidagi amaliy va fundamental savollar beriladi:

1. **Savol: Oddiy Linear Regressionni nima uchun o'ta ko'p (millionlab) ustunlar bo'lgan, lekin qatorlar kam bo'lgan matnli (text) jadvalga qo'llab bo'lmaydi?**
   - **Javob**: Chunki normal tenglamadagi $(X^T X)^{-1}$ teskari matritsasini topish ustunlar qatorlardan ko'p bo'lgan ($n > m$) holatlarda imkonsiz bo'lib qoladi — matritsa singular (teskarilanmas) bo'lib qoladi. Agar Gradient Descent ishlatilsa ham, xotira va vaqt bo'yicha hisoblashlar og'irlashadi va halokatli Overfitting ro'y beradi. Bunday holatda Lasso ($L_1$) yoki Elastic Net ishlatish shart.

2. **Savol: Nima uchun regulyarizatsiyadan oldin ustunlarni standartlashtirish (Scaling / StandardScaler) qat'iy shart va majburiy?**
   - **Javob**: Chunki jarima koeffitsiyenti barcha ustunlarning parametrlariga bir xil bosim o'tkazadi. Agar bir ustunning qiymati millionlarda, ikkinchisiniki esa 1-2 xonali sonlarda bo'lsa, ularning vaznlari turlicha masshtabda bo'ladi. Jarima katta sonli ustunlarning vaznini asossiz ezib tashlaydi. Barcha ustunlarga teng maydon yaratish uchun masshtablash shart.

3. **Savol: Siz model qurdingiz, u a'lo ishlayapti. Ammo biznes buyurtmachisi kelib: "Menga shunchaki bashorat emas, narxga eng ko'p ta'sir qilayotgan atigi 5-6 ta sababni ko'rsatuvchi sodda model ber", dedi. Qaysi algoritmni tanlaysiz?**
   - **Javob**: Lasso Regression ($L_1$). Chunki u avtomatik tarzda ikkinchi darajali ustunlarning vaznini aynan nolga tenglashtirib, faqat eng muhim xususiyatlarnigina saqlab qoladi (Feature Selection).
