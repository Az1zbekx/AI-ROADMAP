# Polinomial Regressiya: Murakkab Algoritmning Eng Sodda Qo‘llanmasi

Ushbu qo‘llanma mashinali o‘rganishdagi eng muhim algoritmlardan biri — **Polinomial Regressiya**ni noldan boshlab professional darajagacha o‘rgatadi. Maqsad — murakkab matematik va amaliy tushunchalarni eng sodda, hayotiy va esda qolarli tilda tushuntirish.

---

## 1. Asosiy Fikr: Chiziqli Modelni Qanday Qilib "Aldaymiz"?

Tasavvur qiling, sizning qo‘lingizda faqat **to‘g‘ri chizg‘ich** bor. Lekin siz qog‘ozga chizilgan **yarim doira** yoki **tepalik** (parabola) shaklidagi nuqtalarni birlashtirishingiz kerak. 
* To‘g‘ri chizg‘ich bilan buni qilib bo‘ladimi? Yo‘q. Chizg‘ich bilan faqat to‘g‘ri chiziq chiziladi.
* Agar nuqtalar egri bo‘lsa, oddiy chiziqli regressiya xatoga yo‘l qo‘yadi. Bunga mashinali o‘rganishda **Underfitting** (o‘rgana olmaslik / o‘jarlik) deyiladi.

### Hiyla nimada?
Biz to‘g‘ri chizg‘ichni sindirmaymiz. Biz **ma’lumotning o‘zini boyitamiz**!
Agar bizda bitta belgi $x$ bo‘lsa, biz kompyuterga yana bitta yangi ustun yasab beramiz: $x^2$ (ya'ni $x$ ning kvadrati).

Kompyuter uchun bu shunchaki ikkinchi ustun:
* 1-ustun: $x_1 = x$
* 2-ustun: $x_2 = x^2$

Endi model o‘sha eski oddiy chiziqli regressiyani ishlatadi, lekin chizmada bu **chiroyli egri chiziq (parabola)** bo‘lib ko‘rinadi. Mana shu sodda hiyla **Polinomial Regressiya** deyiladi.

---

## 2. Formulalar: Aniq, Sodda va Yodda Qoladigan

### 2.1. 1-darajali (Oddiy Chiziqli Regressiya):
$$y = \theta_0 + \theta_1 x$$
* $\theta_0$ (Intercept) — chiziqning $y$ o‘qini qayerdan kesib o‘tishi (boshlang‘ich nuqta).
* $\theta_1$ (Slope/Og‘ish) — to‘g‘ri chiziqning qiyalik burchagi.

### 2.2. 2-darajali Polinom (Kvadratik Regressiya):
$$y = \theta_0 + \theta_1 x + \theta_2 x^2$$
* $\theta_2 x^2$ — mana shu qo‘shimcha chiziqni **egilishga** (parabolaga aylanishga) majbur qiladi.
* Agar $\theta_2 > 0$ bo‘lsa, egri chiziqning og‘zi yuqoriga qaraydi ($\cup$).
* Agar $\theta_2 < 0$ bo‘lsa, egri chiziq tepalikka o‘xshab pastga qaraydi ($\cap$).

### 2.3. $d$-darajali Umumiy Polinom:
$$y = \theta_0 + \theta_1 x + \theta_2 x^2 + \theta_3 x^3 + \dots + \theta_d x^d$$
Bu yerda $d$ — daraja (degree). Daraja qancha oshsa, chiziq shuncha ko‘p to‘lqinlanadi va buraladi.

### 2.4. O‘zaro Ta’sir (Interaction Terms):
Agar bizda ikkita xususiyat bo‘lsa ($a$ va $b$), 2-darajali `PolynomialFeatures` nafaqat $a^2$ va $b^2$ ni, balki ularning ko‘paytmasi $a \cdot b$ ni ham qo‘shadi.
* Bu nima beradi? Agar ikkita omil birgalikda kuchliroq natija bersa (masalan, ta’lim darajasi va ish tajribasi birga oshsa maosh keskin oshadi), model buni $a \cdot b$ orqali darhol payqaydi.

---

## 3. Darajalar Jangi: 1, 2 va 300-daraja

Tasavvur qiling, biz parabolaga o‘xshash shovqinli ma’lumotlarni o‘qityapmiz:

| Daraja | Holat | Hayotiy O‘xshatish | Natija |
| :--- | :--- | :--- | :--- |
| **1-daraja** ($d=1$) | **Underfitting** | *O‘jar o‘quvchi:* Hamma savolga bir xil qisqa javob beradi. Murakkablikni ko‘rmaydi. | Xatolik juda katta. Chiziq tekis o‘tib ketadi. |
| **2-daraja** ($d=2$) | **Good Fit (Optimal)** | *Aqlli o‘quvchi:* Qonuniyatni to‘g‘ri anglaydi, keraksiz shovqinga e’tibor bermaydi. | Haqiqiy egri chiziqni aniq topadi. Eng yaxshi natija. |
| **300-daraja** ($d=300$) | **Overfitting** | *Yodlovchi o‘quvchi:* Kitobdagi hatto vergul va xatolarni ham yodlab olgan, lekin yangi savol bersangiz yiqiladi. | Egri chiziq har bir nuqtaga tushish uchun telbalarcha ilon izi bo‘lib buraladi. Yangi ma’lumotda qulab tushadi. |

---

## 4. Model Xatosining Uchta Dushmani (Bias-Variance Tradeoff)

Har qanday modelning xatosi doim 3 ta narsaning yig‘indisidan iborat bo‘ladi:

$$\text{Jami Xatolik} = \text{Bias}^2 + \text{Variance} + \text{Qisqartirib bo‘lmas shovqin}$$

1. **Bias (Qarashlardagi xatolik / O‘jarlik):**
   * Modelning juda soddaligidan kelib chiqadi.
   * Masalan, ma’lumot egri bo‘lsa-da, chiziqli model "men baribir to‘g‘ri chiziq chizaman" deb turib oladi.
   * **Dori:** Model darajasini oshirish (masalan, 1-darajadan 2-darajaga o‘tish).

2. **Variance (O‘ta sezgirlik / Vahima):**
   * Modelning o‘ta murakkabligidan kelib chiqadi.
   * Bitta yangi nuqta qo‘shilsa, butun egri chiziq o‘zgarib ketadi. Model shovqinni qonuniyat deb o‘ylaydi.
   * **Dori:** Darajani kamaytirish yoki regulyarizatsiya qo‘llash.

3. **Irreducible Error (Qisqartirib bo‘lmas shovqin):**
   * Ma’lumotning o‘zidagi xatoliklar, o‘lchov noaniqliklari. Buni hech qanday algoritm tuzata olmaydi.

---

## 5. Modelni Qanday Tekshiramiz? O‘rganish Egri Chiziqlari (Learning Curves)

Modelimiz kasal bo‘lsa (Underfitting yoki Overfitting), uni qayerdan bilamiz? `learning_curve` yordamida!

### A. Underfitting (Yetarli o‘rgana olmagan) belgisi:
* O‘qitish (Train) xatosi ham yuqori, Validatsiya (Val) xatosi ham yuqori.
* Ikkala chiziq ham tepada bir-biriga juda yaqin yuradi.
* **Qoida:** Agar model underfit bo‘lsa, unga ko‘proq ma’lumot berishdan **foyda yo‘q**! Unga kuchliroq model (yuqori daraja) kerak.

### B. Overfitting (Yodlab olgan) belgisi:
* O‘qitish (Train) xatosi deyarli nol (juda past).
* Validatsiya (Val) xatosi esa ancha yuqori.
* Ikkala chiziq o‘rtasida **katta bo‘shliq (gap)** bor.
* **Qoida:** Bo‘shliqni yo‘qotish uchun yo ma’lumot sonini ko‘paytirish kerak, yoki modelni jilovlash (regulyarizatsiya) kerak.

---

## 6. Jilovlash Tizimi: Ridge va Lasso Regressiya

Agar sizga 10 yoki 20-darajali polinom kerak bo‘lsa, lekin u overfitting bo‘lmasin desangiz, **Regulyarizatsiya (Jazo)** qo‘llaysiz.

* **Ridge ($L_2$ regulyarizatsiya):** Og‘irliklarni ($\theta$) kichraytiradi, lekin hech qachon mutlaq nolga aylantirmaydi. Egri chiziqni silliqlashtiradi.
* **Lasso ($L_1$ regulyarizatsiya):** Eng keraksiz xususiyatlarning og‘irligini **aniq nolga** tenglashtirib yuboradi. Ya'ni xususiyatlarni avtomatik saralaydi (Feature selection).

---

## 7. Oltin Qoida: Nega Standartlashtirish (StandardScaler) SHART?

Tasavvur qiling, sizda uyning maydoni $x = 100$ metr kvadrat.
Agar siz 3-darajali polinom qilsangiz:
* $x = 100$
* $x^2 = 10\,000$
* $x^3 = 1\,000\,000$

Birinchi ustundagi son 100, uchinchisidagi esa 1 million!
Gradient tushishi (Gradient Descent) bu millionlik ustunni ko‘rib sarosimaga tushadi va to‘g‘ri yo‘lni topolmay qoladi.
**Yechim:** Polinomial xususiyatlar qo‘shilgandan keyin **har doim `StandardScaler`** ishlatish shart!

---

## 8. To‘liq Ishchi Kod (Scikit-Learn Pipeline)

Mana eng toza va professional usul — barcha bosqichlarni bitta konveyerga (Pipeline) yig‘ish:

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression

# 1. Sinov uchun egri ma'lumotlar yaratamiz (y = 0.5 * x^2 + x + 2 + shovqin)
np.random.seed(42)
m = 100
X = 6 * np.random.rand(m, 1) - 3
y = 0.5 * X**2 + X + 2 + np.random.randn(m, 1)

# 2. Pipeline (Konveyer) quramiz:
#    a) 2-darajali xususiyatlar qo'shamiz
#    b) Sonlarni bir xil masshtabga keltiramiz
#    c) Chiziqli regressiyani o'qitamiz
poly_pipeline = Pipeline([
    ("poly_features", PolynomialFeatures(degree=2, include_bias=False)),
    ("scaler", StandardScaler()),
    ("lin_reg", LinearRegression())
])

# 3. Modelni o'qitish
poly_pipeline.fit(X, y)

# 4. Yangi nuqtalar uchun bashorat qilish
X_new = np.linspace(-3, 3, 100).reshape(100, 1)
y_new = poly_pipeline.predict(X_new)

# 5. Natijani chizamiz
plt.scatter(X, y, color="blue", label="Haqiqiy ma'lumotlar")
plt.plot(X_new, y_new, color="red", linewidth=2, label="Polinomial Bashorat (degree=2)")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.title("Polinomial Regressiya Natijasi")
plt.show()
```

---

## 9. Xulosa: Cho‘ntak Qoidalari

1. **Egri chiziq kerakmi?** $\rightarrow$ `PolynomialFeatures` orqali yangi darajali ustunlar qo‘shing.
2. **Darajani o‘lchab oling:** 2 yoki 3-daraja ko‘p hollarda yetarli. 100-daraja qilsangiz — model yodlab oladi (Overfitting).
3. **Masshtabni unutmang:** Polinomdan so‘ng har doim `StandardScaler` qo‘shing.
4. **Tekshirish:** `learning_curve` bilan Train va Val xatolarini solishtiring.
5. **Jilovlash:** Agar daraja katta bo‘lsa, `Ridge` yoki `Lasso` bilan modelni tinchlantiring.
