# Overview

2010 yılında kurulan Trendyol, Türkiye'nin lider, dünyanın önde gelen e-ticaret platformlarından biridir. Platform Türkiye, Almanya, Azerbaycan, Körfez Ülkeleri ve son olarak Romanya, Çekya, Slovakya, Polonya, Macaristan, Bulgaristan ve Yunanistan'da yerel dilde özel uygulamalar aracılığıyla 250 bin satıcı ve markayı 42 milyon müşteriyle buluşturuyor.

"Verilerle yaşıyoruz" mottosu Trendyol'un temel değerleri arasında yer alıyor. Bu motto sadece veri bilimi departmanında değil, şirketin tüm departmanlarda (İK, CRM vb.) uygulanıyor. Trendyol'un veri bilimi ekibi, çalışmalarında alışveriş deneyiminin her yönüne dokunan bir yaklaşımı benimsiyor. Bunların bir kısmını aşağıdaki listede görebilirsiniz:

* Müşterinin ana sayfamızı açtığında gördüğü butikler ve bunların sıralaması
* Müşterinin önceki davranışlarına bağlı olarak her müşteriye özel sunulan öneriler
* Müşterinin görüntülediği ürünlere benzer öneriler
* Müşterinin aradığı en alakalı ürünlerin gösterimi
* Dolandırıcılık tespiti
* Sohbet robotu
* Talep tahmini
* Satıcı puanlarının oluşturulması ve aynı ürünü satan farklı satıcıların sıralanması
* Kargo gönderimi

Tüm bu süreçlerde regresyon, sınıflandırma, kümeleme, NLP ve görüntü işleme gibi makine öğrenimine ve optimizasyona dayalı teknolojileri her yönüyle kullanıyoruz. En güzel tarafı da geniş bir veri setimizin olması. Bu yıl düzenlediğimiz Datathon ile siz de bu zorlu, eğlenceli ve benzersiz deneyimin parçası olabilirsiniz.

---

# Problem

Bu aşamada katılımcılar, *Trendyol'un arama verilerini* kullanarak *bir arama teriminin bir ürünle ne kadar alakalı olduğunu* belirlemek üzere çalışacaklar.

**Amaç:** Verilen bir *(arama terimi, ürün)* çifti için ürünün, arama terimiyle:

* **Alakalı** (`1` — relevant)
* **Alakasız** (`0` — irrelevant)

olup olmadığını tahmin eden bir binary model geliştirmektir. Katılımcılardan; arama terimi, ürün ismi, kategori hiyerarşisi ve detaylı ürün özelliklerini (materyal, renk, stil vb.) birlikte kullanan modeller geliştirmeleri beklenmektedir.

Eğitim verisi yalnızca **pozitif** çiftlerden oluşmaktadır. Test seti ise hem alakalı hem alakasız çiftleri içerir. Katılımcıların negatif durumları modele nasıl öğretecekleri tamamen kendi inisiyatiflerindedir.

---

# Değerlendirme

Çözümlerin değerlendirilmesinde **macro-averaged F1** metriği kullanılacaktır. İki sınıf (`0` = irrelevant, `1` = relevant) için F1 skorları ayrı ayrı hesaplanıp eşit ağırlıklı ortalaması alınacaktır:

$$Skor = \frac{F1_{relevant} + F1_{irrelevant}}{2}$$

Her sınıf için:

$$F1_c = \frac{2 \cdot Precision_c \cdot Recall_c}{Precision_c + Recall_c}$$

Leaderboard, submissionlarınızdaki satırların **Public** subset'i üzerinde canlı olarak hesaplanır. Nihai sıralama yarışma sonunda **Private** subset'indeki örnekler üzerinden hesaplanan skora göre belirlenecektir.

---

# Tahmin Formatı

Test setindeki (`submission_pairs.csv`) her satır bir *(arama terimi, ürün)* çiftini temsil eder ve bir `id` ile tanımlanır. Her `id` için ürünün arama terimiyle alakalı olup olmadığını **0** (irrelevant) veya **1** (relevant) olarak tahmin etmelisiniz. Submission dosyası sütun isimlerini içermeli ve `sample_submission.csv` ile birebir aynı formatta olmalıdır:

```csv
id,prediction
TST_a8a83d59d73cce,1
TST_5299616224ebbf,0
TST_465f5410a8a83d,1