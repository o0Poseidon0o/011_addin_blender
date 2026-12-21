# KitCut Pro v2.4 — Ultra-Fast Blender Add-on (3D Print Cut & Join)

Add-on Blender cắt tách mô hình 3D siêu nhanh (không dùng Boolean nặng khi cắt), hỗ trợ đủ **3 phương pháp vẽ đường cắt giống KitCut** (*Chấm Điểm có Hít Rãnh*, *Rê Quấn Vòng 60 FPS*, *Quét / Chọn Rãnh tự động*), tạo khớp chốt âm dương 4 kiểu chuẩn dung sai `mm` và xuất STL hàng loạt. Tương thích **Blender 4.2 – 5.3+**, giao diện song ngữ **Tiếng Việt / English**.

---

## Điểm tối ưu nổi bật ở bản v2.0 (Không treo trên model nặng 100k–300k+ mặt)

- **Động cơ cắt BMesh ZERO-Boolean** (`ops_cut_engine.py`): Thay vì chạy Boolean `EXACT` toàn khối dễ gây đứng máy, v2.0 tách cạnh cục bộ theo đường cong/vòng cắt + đóng nắp đồng bộ kín nước + tách đảo BFS.
- **Tự xử lý mô hình dính nhiều điểm** (như 4 chân tượng gắn liền đế): Cắt từng chân lần lượt, hệ thống tự giữ rãnh cắt kín nắp và tách rời hoàn toàn ngay khi bạn cắt nốt vị trí nối cuối cùng.
- **Tốc độ thực đo trên mô hình 102.400 mặt (Blender 5.3.1)**:
  - `Rê Quấn Vòng`: **~8.5 ms / khung hình** (~117 FPS)
  - `Tách Khối BMesh`: **0.90 giây** (0 cạnh non-manifold)
  - `Đúc Chốt Âm - Dương`: **0.51 giây** (ưu tiên `MANIFOLD` / `FLOAT`, tắt `use_self`)
  - `Giảm Lưới 50%`: **0.88 giây**
  - `Kiểm tra lưới kín nước (NumPy)`: **~60 ms**

---

## Tính năng chi tiết

### 1. Chuẩn bị Model (Header cố định)
- **Mở file 1 nút**: Nhập `STL`, `OBJ`, `GLB`, `GLTF`, `FBX` (tự nhận diện STL theo `mm`, quy đổi về `cm` và đặt sát sàn `Z = 0`).
- **Chỉnh cỡ theo `cm`** (`Cao / Ngang / Sâu`) + **Đồng bộ tỉ lệ** + cảnh báo khi model đã cắt.
- **Giảm Lưới giữ nét** cho model AI nặng + **Làm Sạch Lưới**.

### 2. Tab 1 — Cắt Tách (Bước A + Bước B)
- **Chấm Điểm (`Chấm Điểm`)**:
  - Click chấm điểm trực tiếp trên bề mặt; đường cắt tự **bám bề mặt & hít vào rãnh lõm** theo thời gian thực (phím `R` bật/tắt Hít Rãnh, chuột phải/Backspace bỏ điểm, chuột giữa xoay tự do).
  - Click lại vào **điểm đầu tiên** (phát sáng xanh dương) để khép vòng và chuyển ngay sang **chế độ kéo chỉnh nút xanh** (kéo nút để chỉnh, click lên dây để thêm nút, click phải nút để xóa, `Enter` xác nhận).
- **Rê Quấn Vòng (`Rê Quấn Vòng`)**:
  - Rê chuột tới cổ, vai, cánh tay, cổ tay, eo, cổ chân — vòng trắng tự ôm cục bộ đúng bộ phận đó (không ăn sang tay/chân bên kia).
  - Phím tắt: `Tab` đổi hướng (`Ngang Z` / `Dọc X` / `Dọc Y` / `Theo góc nhìn`), `Q / E` nghiêng vòng (`Shift` chỉnh mịn 1°), `W / S` xoay góc phương vị, `Click Trái` chốt vòng, `Esc` hủy.
- **Quét / Chọn Rãnh (`Quét / Chọn Rãnh`)**:
  - Rê chuột tới rãnh rõ (cổ giày, thắt lưng, cổ tay, đường viền giáp đế, hoặc chi tiết vỏ rời gộp chung object) và dừng nhẹ → tự hiện vùng tô cam + vòng vàng ôm khít rãnh kèm thanh hướng dẫn dưới màn hình 3D.
  - **`Enter` / `Space` / `Shift + Click Trái`** để **tách ngay lập tức** đúng vùng tô cam đó (kể cả dính nhiều cầu nối), hoặc **`Click Trái`** để chốt vùng rồi bấm nút **`TÁCH KHỐI THEO CURVE`** ở N-Panel. `[ / ]` hoặc `Shift + Cuộn chuột` để đổi cỡ vùng (`Nhỏ / Vừa / Lớn`).
- **Tô Chọn Tách Phần (`Tô Chọn Tách Phần`)**: Dùng cọ tô trực tiếp lên các bộ phận dính nhiều vị trí (như **cây đinh ba** dính cả bàn tay lẫn bệ sóng, áo choàng, vũ khí, vương miện — kể cả chi tiết rời nằm chung 1 object). Tự động **Xuyên Mặt Sau (`X`)** cho chi tiết mảnh (vũ khí/cán đinh ba), **tự lấp 100% lỗ hổng chưa tô (`B`)** để không bao giờ rớt mảnh vụn lơ lửng, **tự hít viền vào rãnh lõm** và **làm trơn đường cắt Taubin 6 vòng** chống răng cưa! Bấm nút xanh **`TÁCH NGAY`** ở dưới màn hình 3D (hoặc `Enter`).
- **Mẹo cắt sạch nhất cho Đinh Ba / Bàn Tay**: Dùng **`Rê Quấn Vòng`** cắt 2 nhát phẳng (1 nhát chân đinh ba chạm sóng + 1 nhát cổ tay hoặc trên/dưới nắm tay) → tách phẳng CNC 100% không phạm ngón tay!
- **Tinh chỉnh đường cắt**: **Chỉnh / Chấm Tiếp Điểm**, **Hít Rãnh Lõm**, **Làm Mượt Tròn**, **Xem Trước Mặt Cắt**, **Mặt Cắt Phẳng** (xoay nhanh `Z/X/Y`).
- **Bước B — Cắt Tách**: **TÁCH KHỐI THEO CURVE**, **Hàn Lại 2 Mảnh**, **Về Như Cũ** (khôi phục bản gốc ẩn từ `KitCut_Backups`).

### 3. Tab 2 — Tạo Khớp (Chốt Âm Dương + Hốc Lõm Giấu Viền)
- **4 Kiểu Chốt**: `Trụ Vát (Tròn)`, `Vuông Chống Xoay`, `Lục Giác (Hex)`, `Hình Thang / Đuôi Én` (`1–4` chốt, dung sai `mm`).
- **Xem Trước Kép X-Ray (Chốt Xanh Lá + Lỗ Âm Xanh Dương / ĐỎ)**: Tự động kiểm tra xem lỗ âm có đâm thủng vỏ cánh tay/chi tiết nghiêng không — nếu bị cắt phạm vỏ sẽ báo **ĐỎ RỰC** ngay trước khi đúc.
- **Tự Chống Phạm Vỏ khi Đúc (`Auto Anti-Breakthrough` — BẬT mặc định) & `Auto-Fit`**: Dò trục xương 3D bên trong tay/chân nghiêng bằng tia BVH (không bị phần thân/ngực kế bên làm nhiễu trên tượng nặng 100k–300k mặt) — ngay cả khi bấm **`ĐÚC MỘNG ÂM - DƯƠNG`** trực tiếp, hệ thống tự động nghiêng chốt theo trục bắp tay và giữ thành vỏ dày ≥ `1.8 mm`, loại bỏ hoàn toàn lỗi chốt cắt phạm ra ngoài da!
- **Tự xóa chốt cũ khi đúc lại + `Hoàn Tác Khớp`**: Loại bỏ hoàn toàn lỗi rãnh hở quanh chân chốt khi đảo chiều hoặc chỉnh lại chốt.
- **Hốc Lõm Giấu Viền (`Hốc Lõm`)**: Phù hợp gắn chân đinh ba vào bệ sóng, bàn tay, tai, sừng, phụ kiện nhỏ — chỉnh *Tỉ lệ cỡ hốc (%)*, *Sâu hốc (mm)*, *Dung sai (mm)*.

### 4. Tab 4 — Xuất File (Batch STL Export)
- Quét danh sách mảnh tức thì (không treo khi chuyển tab), nút **Kiểm Tra Lưới** siêu nhanh bằng NumPy, **Vá Lưới Nhanh**, đổi tên file từng mảnh, xuất STL hàng loạt chuẩn `mm` (Bambu Studio / OrcaSlicer / PrusaSlicer / Cura / Chitubox / Lychee).

---

## Cài đặt vào Blender (4.2 – 5.3+)

1. Nếu trước đó đã cài bản v1.0, vào `Edit > Preferences > Add-ons / Get Extensions` gỡ bản cũ trước (hoặc cài đè).
2. Chọn menu góc phải trên (`⌄`) → **Install from Disk...** → chọn `dist/kitcut_pro-2.4.0.zip`.
3. Ở 3D Viewport bấm phím **`N`** → mở tab **`KitCut`**.

---

## Chạy kiểm thử & Build lại gói

```powershell
# Chạy 14 bộ test + benchmark 102.400 mặt trong Blender 5.3
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --factory-startup --python-exit-code 1 --python tests/test_phase1_blender.py

# Đóng gói extension .zip
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --command extension build --source-dir kitcut_pro --output-dir dist
```
