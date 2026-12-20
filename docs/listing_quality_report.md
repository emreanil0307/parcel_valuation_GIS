# İlan verisi kalite raporu

Ham satır: **112** · kullanılabilir (exclude=0): **101** · koordinatı olan: **0** · modele girmeye hazır (kullanılabilir + koordinatlı): **0** / hedef 300

> ⚠️ Hedefe **300** hazır ilan eksik (kullanılabilir ilan açısından eksik: 199).

> 🔒 **64** satırdaki satıcı adı temizlendi (sütun: satici_adi). Ödev satıcı adı/telefon kaydını yasaklıyor: orijinal dosyanızdan da bu sütunu silin ve rapora/depoya koymayın.

## Tarih
- İlan tarihleri: 2026-05-22 → 2026-12-03 (195 gün)
- Son 61 gün içindeki ilan: 37
- Ödev, ilanların kısa sürede (örn. 2 ay) toplanmasını ister; bu tarihler *ilan* tarihidir, *toplama* tarihlerini ayrıca not edin.
- Aylara göre: 2026-05: 4, 2026-06: 7, 2026-07: 9, 2026-08: 21, 2026-09: 32, 2026-10: 26, 2026-11: 8, 2026-12: 5

## İmar dağılımı (kullanılabilir ilanlar)
- Tarla: 47
- Konut: 46
- Sanayi: 5
- Ticari: 3

## Mahalle dağılımı
- Gazi: 12
- Malıköy: 11
- Polatlar: 8
- Ücret: 7
- Yenihisar: 7
- Bacı: 6
- Alagöz: 4
- Hürriyet: 4
- Mustafa Kemal: 4
- Çiçektepe: 4
- Yenipeçenek: 3
- Cumhuriyet: 3
- Çokören: 2
- Türkobası: 2
- Fevzi Çakmak: 2
- Mevlana: 2
- Yenikayı: 2
- Osmaniye: 2
- Mülk: 2
- Akçaören: 1
- Tatlar: 1
- 29 Ekim: 1
- Alcı OSB: 1
- Anayurt: 1
- Kesiktaş: 1
- İstiklal: 1
- Malazgirt: 1
- Girmeç: 1
- Ahi Evran OSB: 1
- Saraycık: 1
- Hisarlıkaya: 1
- Esenler: 1
- İlyakut: 1

## Birim fiyat (TL/m²)
- count: 101
- mean: 4,422
- std: 4,516
- min: 319
- 25%: 1,157
- 50%: 3,251
- 75%: 5,526
- max: 24,464

## Dışlanan / sorunlu satırlar (11)
- `134470-184` (Törekent): birim fiyat gerçekçi değil (<20 veya >200.000 TL/m²): fiyat/alan hatası olabilir; çok büyük alan (>200.000 m²): hisse fiyatı olabilir; Tarla grubunun medyanından çok uzak birim fiyat; koordinat eksik
- `8315-17394` (Cumhuriyet): imar belirsiz: imar_durumu girin (Konut/Ticari/Sanayi/Turizm/Tarla) sonra exclude=0 yapın; koordinat eksik
- `129454-275` (Yenikayı): imar belirsiz: imar_durumu girin (Konut/Ticari/Sanayi/Turizm/Tarla) sonra exclude=0 yapın; koordinat eksik
- `147291-345` (Hürriyet): imar belirsiz: imar_durumu girin (Konut/Ticari/Sanayi/Turizm/Tarla) sonra exclude=0 yapın; koordinat eksik
- `129454-281` (Yenikayı): imar belirsiz: imar_durumu girin (Konut/Ticari/Sanayi/Turizm/Tarla) sonra exclude=0 yapın; koordinat eksik
- `162185-556` (Hürriyet): olası mükerrer (aynı m², fiyat ve mahalle): aynı arsaysa exclude=1 bırakın, değilse 0 yapın; koordinat eksik
- `144266-156` (Ücret): olası mükerrer (aynı m², fiyat ve mahalle): aynı arsaysa exclude=1 bırakın, değilse 0 yapın; koordinat eksik
- `87791-278602` (Yenihisar): imar belirsiz: imar_durumu girin (Konut/Ticari/Sanayi/Turizm/Tarla) sonra exclude=0 yapın; koordinat eksik
- `52847-3118` (Malıköy): olası mükerrer (aynı m², fiyat ve mahalle): aynı arsaysa exclude=1 bırakın, değilse 0 yapın; koordinat eksik
- `147291-477` (Hürriyet): olası mükerrer (aynı m², fiyat ve mahalle): aynı arsaysa exclude=1 bırakın, değilse 0 yapın; koordinat eksik
- `87791-278601` (Yenihisar): imar belirsiz: imar_durumu girin (Konut/Ticari/Sanayi/Turizm/Tarla) sonra exclude=0 yapın; koordinat eksik

İmar bilgisi `arsa tipi` sütunundan doldurulan satır: 14
