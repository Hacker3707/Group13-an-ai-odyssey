# Improved Binary WOA (issue #26)

Thực nghiệm 4 hướng cải tiến Binary WOA mà issue #26 đề xuất, thêm một biến thể kết hợp không có V-shaped, để xác định cơ chế nào thật sự hiệu quả.

## Cài đặt

Mã nguồn nằm trong `algorithms/ibwoa.py`. Lớp `ImprovedBinaryWOASolver` giữ nguyên cơ chế cập nhật vị trí của WOA. Mỗi cơ chế cải tiến được bật/tắt độc lập bằng một tham số:

| Tham số | Cơ chế | Cách làm |
| --- | --- | --- |
| `v_shaped` | V-shaped transfer function | Xác suất lật bit hiện tại là \|tanh(dx)\|, trong đó dx là bước dịch chuyển của cá voi trong vòng (giống vận tốc trong Binary PSO) |
| `two_stage_repair` | Two-stage Repair | Bỏ vật có tỉ số v/w thấp cho tới khi hợp lệ, sau đó thêm vật có tỉ số v/w cao còn vừa túi |
| `nonlinear_mutation` | Nonlinear convergence + Mutation | a = 2(1 - (t/T)²), kèm đột biến lật bit với xác suất 1/n |

Tắt cả ba cơ chế thì `ImprovedBinaryWOASolver` cho kết quả **giống hệt** `BinaryWOASolver` với cùng seed (có kiểm thử `TestEquivalenceWithBWOA`). Vì vậy mọi khác biệt đo được đều do cơ chế được bật gây ra.

`build_ibwoa_variants()` tạo sẵn các biến thể:

| Biến thể | V-shaped | Two-stage Repair | Nonlinear + Mutation |
| --- | :---: | :---: | :---: |
| IBWOA-1 V-shaped | ✓ | | |
| IBWOA-2 Two-stage Repair | | ✓ | |
| IBWOA-3 Nonlinear + Mutation | | | ✓ |
| IBWOA-4 Combined | ✓ | ✓ | ✓ |
| IBWOA-5 Repair + Nonlinear | | ✓ | ✓ |

## Cách chạy

```bash
python -m evaluation.benchmark_ibwoa_variants --quick   # chạy nhanh để kiểm tra
python -m evaluation.benchmark_ibwoa_variants           # bản đầy đủ, khoảng 15 phút
python -m pytest tests/test_ibwoa.py
```

Kết quả lưu trong `evaluation/results/ibwoa/`:

- `ibwoa_runs.csv`: từng lần chạy.
- `ibwoa_summary.csv`: tổng hợp theo bộ dữ liệu.
- `ibwoa_overall.csv`: tổng hợp toàn bộ.
- `ibwoa_vs_bwoa.csv`: thắng/hòa/thua so với BWOA gốc.
- `ibwoa_gap_by_size.csv`: gap theo loại dữ liệu và n.
- `figures/`: biểu đồ.

## Cấu hình thực nghiệm

- 21 bộ dữ liệu với n từ 15 đến 500, gồm 3 loại tương quan.
- 30 cá voi, 100 vòng, 20 lần chạy mỗi biến thể với seed 0 đến 19.
- Mọi biến thể dùng chung seed nên so sánh được theo từng cặp.
- Giá trị tối ưu tham chiếu lấy từ Branch and Bound của nhóm. Hai bộ tương quan mạnh n = 200 và n = 500 hết 30 giây nên dùng quy hoạch động, chỉ để tham chiếu.

## Kết quả

| Biến thể | Gap TB (%) | Gap lớn nhất (%) | Tỉ lệ đạt tối ưu | Vòng cải thiện cuối (TB) | Thời gian TB (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Binary WOA gốc | 0,123 | 1,495 | 51,4% | 20,8 | 0,788 |
| IBWOA-1 V-shaped | 5,418 | 25,184 | 12,4% | 24,5 | 0,062 |
| IBWOA-2 Two-stage Repair | 0,066 | 1,495 | 76,4% | 11,6 | 0,187 |
| IBWOA-3 Nonlinear + Mutation | 0,033 | 1,319 | 64,3% | 15,7 | 0,115 |
| IBWOA-4 Combined | 1,659 | 14,918 | 45,7% | 37,7 | 0,151 |
| **IBWOA-5 Repair + Nonlinear** | **0,015** | 1,319 | **84,5%** | 8,7 | 0,196 |

So với Binary WOA gốc trên cùng bộ dữ liệu và cùng seed (420 cặp):

| Biến thể | Thắng | Hòa | Thua |
| --- | ---: | ---: | ---: |
| IBWOA-1 V-shaped | 16 | 44 | 360 |
| IBWOA-2 Two-stage Repair | 165 | 234 | 21 |
| IBWOA-3 Nonlinear + Mutation | 96 | 292 | 32 |
| IBWOA-4 Combined | 61 | 147 | 212 |
| **IBWOA-5 Repair + Nonlinear** | **182** | 230 | **8** |

![Gap theo loại dữ liệu](results/ibwoa/figures/ibwoa_gap_by_type.png)
![Đường hội tụ n = 500 tương quan yếu](results/ibwoa/figures/ibwoa_convergence_knapsack_n500_weakly_correlated.png)

## Nhận xét

- **Two-stage Repair là cơ chế đơn lẻ hiệu quả nhất.**
  - Tỉ lệ đạt tối ưu tăng từ 51,4% lên 76,4%, thắng BWOA gốc 165 cặp, chỉ thua 21 cặp.
  - Giai đoạn ADD lấp phần sức chứa còn trống mà bước sửa nghiệm cũ bỏ phí.
- **Nonlinear + Mutation cũng có ích.**
  - Gap trung bình giảm từ 0,123% xuống 0,033%.
  - Đường hội tụ ở n = 500 tiếp tục đi xuống sau vòng 20, trong khi bản gốc gần như đứng yên.
- **V-shaped làm kết quả xấu đi rõ rệt.**
  - Gap tăng lên 5,4%, riêng bộ không tương quan n = 200 tới 20%.
  - Nguyên nhân: hàm chữ V chỉ quyết định lật hay giữ bit của chính con cá voi đó. Chuỗi bit vì thế tách khỏi vị trí của con đầu đàn và trôi gần như ngẫu nhiên. Với hàm sigmoid, bit được giải mã trực tiếp từ vị trí, nên vẫn bám theo con tốt nhất.
  - Nhóm đã thử thêm cách áp dụng hàm V lên chính vị trí (thay cho bước dịch chuyển). Kết quả cũng kém tương tự: gap 21% ở bộ không tương quan n = 200.
- **Kết hợp cả ba (IBWOA-4) không phải tốt nhất.**
  - V-shaped kéo cả tổ hợp xuống: gap 1,659%, thua BWOA gốc 212 cặp.
  - Bỏ V-shaped (IBWOA-5) cho kết quả tốt nhất mọi mặt: gap 0,015%, tỉ lệ đạt tối ưu 84,5%, chỉ thua 8 trên 420 cặp.
- **Đọc chỉ số "vòng cải thiện cuối" phải kèm gap.**
  - IBWOA-5 dừng cải thiện sớm (vòng 8,7) vì đã chạm tối ưu, không phải vì kẹt.
  - IBWOA-4 cải thiện tới vòng 37,7 nhưng xuất phát từ nghiệm kém.
- **Thời gian chạy của IBWOA thấp hơn BWOA gốc khoảng 4 tới 10 lần.** Lý do không nằm ở ba cơ chế. Bước sửa nghiệm mới cộng dồn trọng lượng, trong khi bản gốc tính lại tổng trọng lượng sau mỗi lần bỏ một vật.

**Đề xuất:** chọn **IBWOA-5 (Two-stage Repair + Nonlinear + Mutation)** làm bản WOA cải tiến chính của đồ án. Đây chưa phải quyết định cuối cùng, nhóm cần thống nhất lại.

---

## Biến thể bổ sung (đề xuất thêm sau #26)

Ba cơ chế mới được thử trên nền IBWOA-5. Bản Coeff Vector WOA của Hà (`algorithms/ibwoa_vectorAC.py`) cũng được đánh giá luôn trong lần chạy này.

| Tham số mới | Cơ chế | Cơ sở |
| --- | --- | --- |
| `restart_after=15` | Khởi tạo lại ngẫu nhiên một nửa đàn khi lời giải tốt nhất đứng yên 15 vòng | Lấy lại độ đa dạng khi kẹt, tương tự leo đồi khởi động lại ngẫu nhiên (chương 4) |
| `local_search=True` | Leo đồi trên lời giải tốt nhất mỗi khi nó đổi: đổi 1 vật đang chọn lấy 1 vật chưa chọn nếu tổng giá trị tăng mà vẫn vừa túi, lặp tới khi hết bước tốt hơn | Leo đồi (hill climbing, chương 4) |
| `vector_coefficients=True` | A và C là vector, mỗi chiều tự chọn vây mồi hay khám phá | Ý tưởng của bản Coeff Vector WOA |

| Biến thể | Nền | Thêm |
| --- | --- | --- |
| IBWOA-6 Restart | IBWOA-5 | Restart |
| IBWOA-7 Local Search | IBWOA-5 | Local Search |
| IBWOA-8 Vector Coefficients | IBWOA-5 | Vector Coefficients |
| IBWOA-9 Restart + Local Search | IBWOA-5 | Restart và Local Search |

Cách chạy:

```bash
python -m evaluation.benchmark_ibwoa_variants --set extra            # khoảng 20 phút
python -m evaluation.benchmark_ibwoa_variants --set extra --quick
```

Kết quả nằm trong `evaluation/results/ibwoa_extra/`. Cấu hình giống phần trên: 21 bộ dữ liệu, 30 cá voi, 100 vòng, 20 lần chạy.

### Kết quả

| Biến thể | Gap TB (%) | Gap lớn nhất (%) | Tỉ lệ đạt tối ưu | Thời gian TB (s) |
| --- | ---: | ---: | ---: | ---: |
| Binary WOA gốc | 0,123 | 1,495 | 51,4% | 0,779 |
| Coeff Vector WOA (Hà) | 0,094 | 1,495 | 53,6% | 0,800 |
| IBWOA-5 Repair + Nonlinear | 0,015 | 1,319 | 84,5% | 0,192 |
| IBWOA-6 Restart | 0,017 | 1,495 | 86,0% | 0,195 |
| IBWOA-7 Local Search | 0,010 | 0,800 | 89,5% | 0,168 |
| IBWOA-8 Vector Coefficients | 0,029 | 1,495 | 78,6% | 0,213 |
| **IBWOA-9 Restart + Local Search** | **0,006** | **0,800** | **91,9%** | 0,173 |

So từng cặp trên cùng bộ dữ liệu và cùng seed (420 cặp):

| Biến thể | So với BWOA gốc (thắng / hòa / thua) | So với IBWOA-5 (thắng / hòa / thua) |
| --- | --- | --- |
| Coeff Vector WOA (Hà) | 84 / 262 / 74 | 9 / 239 / 172 |
| IBWOA-6 Restart | 181 / 235 / 4 | 16 / 394 / 10 |
| IBWOA-7 Local Search | 200 / 212 / 8 | 47 / 360 / 13 |
| IBWOA-8 Vector Coefficients | 174 / 230 / 16 | 13 / 367 / 40 |
| **IBWOA-9 Restart + Local Search** | **204 / 213 / 3** | **55 / 353 / 12** |

![Gap theo loại dữ liệu, biến thể bổ sung](results/ibwoa_extra/figures/ibwoa_extra_gap_by_type.png)

### Nhận xét

- **Leo đồi (Local Search) là cơ chế bổ sung có ích nhất.**
  - So với IBWOA-5: tỉ lệ đạt tối ưu tăng từ 84,5% lên 89,5%, gap lớn nhất giảm từ 1,319% xuống 0,800%. Thắng 47 cặp, thua 13 cặp.
  - Thời gian không tăng (0,168 so với 0,192 giây), vì leo đồi chỉ chạy trên lời giải tốt nhất và chỉ khi lời giải đó vừa đổi.
- **Restart đứng riêng gần như không thay đổi gì.**
  - Hòa IBWOA-5 ở 394/420 cặp.
  - Hai cơ chế sửa nghiệm và đột biến của IBWOA-5 đã giữ được độ đa dạng, nên khởi tạo lại không giúp thêm nhiều.
- **Kết hợp Restart và Local Search (IBWOA-9) cho kết quả tốt nhất.**
  - Gap trung bình 0,006%, tỉ lệ đạt tối ưu 91,9%.
  - Chỉ thua BWOA gốc 3 trên 420 cặp, thắng IBWOA-5 55 cặp và thua 12 cặp.
  - Restart tạo điểm xuất phát mới, leo đồi đẩy điểm đó lên tối ưu cục bộ.
- **Vector Coefficients.**
  - Trên nền BWOA gốc (bản của Hà): gap trung bình giảm nhẹ từ 0,123% xuống 0,094%, nhưng thắng thua gần ngang nhau (84 thắng, 74 thua).
  - Thêm vào IBWOA-5 (IBWOA-8) thì kém hơn IBWOA-5: thua 40 cặp, thắng 13 cặp.
  - Có thể do mỗi chiều chọn vây mồi hay khám phá riêng nên chuỗi bit bị xáo nhiều hơn, làm giảm tác dụng của bước sửa nghiệm.

**Đề xuất cập nhật:** dùng **IBWOA-9 (Two-stage Repair + Nonlinear + Mutation + Restart + Local Search)** làm bản WOA cải tiến chính. Nếu nhóm muốn ít cơ chế hơn để dễ trình bày thì IBWOA-7 gần tốt bằng mà chỉ thêm leo đồi.
