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
