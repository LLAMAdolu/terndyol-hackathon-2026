# Aşama 1 – Kaggle Ürün Terim İlişkilendirme Yarışması

**Amaç:** Verilen bir (arama terimi, ürün) çiftinin birbirleri ile:

- **Alakalı** (1 - relevant)
- **Alakasız** (0 - irrelevant)

olma durumunu tahmin eden bir binary model geliştirmektir. Katılımcılardan; arama terimi, ürün ismi, kategori hiyerarşisi ve detaylı ürün özelliklerini (materyal, renk, stil vb.) birlikte kullanan modeller geliştirmeleri beklenmektedir.

---

# Aşama 1 – Kaggle Ürün Terim İlişkilendirme Yarışması

### Senaryo 1

1. **Arama Terimi:** porselen yemek tabağı
2. **Ürün İsmi:** Book Lovers Makarna Tabağı
3. **Ürün Kategorisi:** Sofra / Mutfak / Tabak
4. **Ürün Özellikleri:**
    - Materyal: Porselen
    - Stil: Modern
5. **Ürün - Terim Alakası:** VAR

### Senaryo 2

1. **Arama Terimi:** ayaklı askılık
2. **Ürün İsmi:** Dekoratif Priz Çerçevesi
3. **Ürün Kategorisi:** Antre & Hol / Askılık
4. **Ürün Özellikleri:**
    - Stil: Klasik
    - Boyut: 14x14
5. **Ürün - Terim Alakası:** YOK

---

# Aşama 1 – Kaggle Ürün Terim İlişkilendirme Yarışması

## Sağlanan Veriseti

### `items.csv`
**Açıklama:** Ürün kataloğu.

| Kolon Adı | Veri Tipi | Açıklama |
| :--- | :--- | :--- |
| `item_id` | string | Hash tabanlı ürün kimliği (örn. `ITEM_7d18e2e51ef1`) |
| `title` | string | Ürün başlığı |
| `category` | string | Ürün kategori zinciri (örn. `ayakkabı/spor ayakkabı/sneaker`) |
| `brand` | string | Ürünün markası |
| `gender` | string | Ürüne tanımlı cinsiyet etiketi (`kadın`, `erkek`, `unisex`, `unknown`) |
| `age_group` | string | Ürüne tanımlı yaş grubu (`yetişkin`, `çocuk`, `bebek`, `unknown`) |
| `attributes` | string | `anahtar: değer, ...` formatında ürün özellikleri. |

### `terms.csv`
**Açıklama:** Arama terimi kataloğu.

| Kolon Adı | Veri Tipi | Açıklama |
| :--- | :--- | :--- |
| `term_id` | string | Hash tabanlı arama terimi kimliği (örn. `TERM_ccfefd8a`) |
| `query` | string | Arama terim metni |

---

# Aşama 1 – Kaggle Ürün Terim İlişkilendirme Yarışması

## Sağlanan Veriseti

### `training_pairs.csv`
**Açıklama:** Eğitim için kullanılabilecek hazır pozitif terim-ürün çiftleri.

| Kolon Adı | Veri Tipi | Açıklama |
| :--- | :--- | :--- |
| `id` | string | Çift kimliği (örn. `TRN_23f5d7fbae`) |
| `term_id` | string | `terms.csv` 'ye referans |
| `item_id` | string | `items.csv` 'ye referans |
| `label` | int64 | Her zaman `1` (relevant) |

### `submission_pairs.csv`
**Açıklama:** Tahmin yapılacak test terim-ürün çiftleri.

| Kolon Adı | Veri Tipi | Açıklama |
| :--- | :--- | :--- |
| `id` | string | Çift kimliği (örn. `TST_a8a83d59d73cce`) — submission'da bu hashler kullanılmalıdır |
| `term_id` | string | `terms.csv` 'ye referans |
| `item_id` | string | `items.csv` 'ye referans |

### `sample_submission.csv`
**Açıklama:** Örnek submission dosyası (temsilen tüm tahminler `0`).

| Kolon Adı | Veri Tipi | Açıklama |
| :--- | :--- | :--- |
| `id` | string | `submission_pairs.csv` 'deki her çift için hash |
| `prediction` | int64 | Tahmin (Örnek dosyada tümü `0`) |

---

# Aşama 1 – Kaggle Ürün Terim İlişkilendirme Yarışması

### Tablo 1: `submission_pairs.csv` (Örneklem)
| id | term_id | item_id |
| :--- | :--- | :--- |
| TST_a8a83d59d73cce | TERM_c5fe04a5 | ITEM_5299616224eb |
| TST_75c8487dbdddb9 | TERM_b73fe1be | ITEM_592d709bccf5 |
| TST_791a89d8941e1d | TERM_f4b5e486 | ITEM_0f2572b50b02 |
| TST_d5af768db88c48 | TERM_37109a5e | ITEM_a672335e5e61 |
| TST_95f91e824a43c6 | TERM_5da78042 | ITEM_fa2ce35a53a3 |
| TST_f349087d71518c | TERM_5a24bc79 | ITEM_0c8ab060e6c8 |
| TST_a27618a5355620 | TERM_a1e2a08d | ITEM_6a18ffb156c9 |
| TST_576781749c1a85 | TERM_123de623 | ITEM_f79ee0b7ba6b |

### Tablo 2: `terms.csv` (Örneklem)
| term_id | query |
| :--- | :--- |
| TERM_ccfefd8a | tesettür blazer ceket takım |
| TERM_0f7c51f4 | güral porselen 6 kişilik yemek takımı |
| TERM_27885710 | aker kaban |
| TERM_31ea1bf8 | siyah şapka |
| TERM_dd729db9 | sambae |
| TERM_d2e53f83 | makyaj altı baz |
| TERM_76c9a96a | okul ihtiyaçları |
| TERM_23f05c05 | motor sticker |
| TERM_9f887d94 | polaris ev terliği |

### Tablo 3: `items.csv` (Örneklem)
| item_id | title | category | brand | gender | age_group | attributes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ITEM_3a515fb7125d | erkek kumaş usb kulaklık çıkışlı bodybag göğüs ve omuz çantası... | aksesuar/çanta/omuz çantası | newish polo | erkek | yetişkin | materyal: tekstil, deri ... |
| ITEM_94fe5db929cd | orijinal italyan charm bileklik kişiselleştirilebilir siyah-gümüş kalp ... | aksesuar/takı & mücevher/bileklik/çel... | nomination | unisex | yetişkin | taş cinsi: yok, renk: gr... |
| ITEM_576afa5db9a1 | kupa bardak alchemist high | ev & mobilya/ev/sofra & mutfak/sofra... | qivi | unknown | unknown | materyal: seramik, pa... |
| ITEM_846531067083 | çizgili geniş kol koton gömlek | giyim/üst giyim/gömlek | ayhan | kadın | yetişkin | desen: çizgili, kalıp: r... |
| ITEM_1c3943c4d220 | kapaklı katlanabilir puantiyeli pembe 60 litre çamaşır sepeti | ev & mobilya/ev/ev gereçleri/çamaşır... | serstil | unknown | unknown | materyal: polipropilen,... |
| ITEM_5261384a9f76 | parmak led modül cob ledli beyaz su geçirmez (12 v)(10 adet) | otomobil & motosiklet/otomobil yede... | carub | unknown | unknown | araç marka ve model:... |
| ITEM_24f6f7250e3c | ahşap kirpi bultak dikkat akıl zeka mantık ve strateji oyunu | anne & bebek & çocuk/oyuncak/kutu... | avda | unknown | çocuk | oyuncu sayısı: belirtil... |
| ITEM_1cd5e4971f90 | güneş enerjili bahçe aydınlatma sokak lambası 8 gözlü solar har... | bahçe & elektrikli el aletleri/bahçe/ba... | technosmart | unknown | unknown | tip: bahçe aydınlatma,... |

---

# Aşama 1 – Kaggle Ürün Terim İlişkilendirme Yarışması

Test setindeki (`submission_pairs.csv`) her satır bir *(arama terimi, ürün)* çiftini temsil eder ve bir `id` ile tanımlanır. Her `id` için ürünün arama terimiyle alakalı olup olmadığını **0** (irrelevant) veya **1** (relevant) olarak tahmin etmelisiniz.
Submission dosyası sütun isimlerini içermeli ve `sample_submission.csv` ile birebir aynı formatta olmalıdır:

```csv
id,prediction
TST_a8a83d59d73cce,1
TST_5299616224ebbf,0
TST_465f5410a8a83d,1
```

* `prediction` sütunu yalnızca **0** veya **1** değerlerini içermelidir.
* Submission dosyası `submission_pairs.csv` ile **aynı satır sayısına** ve **aynı `id` kümesine** sahip olmalıdır.

---

# Aşama 1 – Kaggle Ürün Terim İlişkilendirme Yarışması

## Veriye Ait Önemli Notlar

* Tüm ürün (`item_id`) ve arama terimi (`term_id`) kimlikleri anonimleştirilmiş formattadır.
* **`training_pairs.csv`** yalnızca pozitif (relevant, `label = 1`) çiftler içerir. Tahmin edilmesi gereken test verisinde negatif çiftler de bulunmaktadır. <span style="color: #ff6600;">**Eğitim için negatif örnek üretiminde yarışmacılar istediği stratejiyi kullanabilir.**</span>

---

# Aşama 1 – Kaggle Ürün Terim İlişkilendirme Yarışması

**Hedef:** Verilen bir (arama terimi, ürün) çiftinin birbirleri ile olan alaka durumunu tahmin etmek.

**Yarışma Ortamı:** Kaggle

**Yarışma Metriği:**

$$ rac{F1_{relevant} + F1_{irrelevant}}{2} $$

**Yarışma Başlangıç Günü:** 26 Haziran 2026

**Yarışma Bitiş Günü:** 17 Temmuz 2026