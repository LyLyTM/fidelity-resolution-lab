# fidelity-resolution-lab

Mô phỏng đồ chơi của **The Fidelity-Resolution Principle**
([arXiv:2612.24328](https://arxiv.org/abs/2612.24328), nộp 15/12/2026):
credit RL ở độ phân giải mịn (GAE λ nhỏ, dựa vào critic) chỉ lợi khi
fidelity của critic ở đúng độ phân giải đó đủ cao; dưới điểm giao nhau,
credit thô kiểu outcome-level (không critic) thắng. Bài báo công bố sai số
critic cố định/dùng chung trạng thái tương tự nâng ngưỡng fidelity cần
thiết từ ρ≈0,39 lên ≈0,77 (số tác giả công bố, chưa tái lập nguyên trạng —
repo này kiểm chứng cơ chế bằng mô hình giải tích + Monte Carlo riêng).

*English summary: a stylised trajectory where each step has a known true
contribution, a critic with tunable fidelity ρ and tunable error structure,
and GAE(λ) credit from fine (λ=0) to coarse (λ→1). Exact advantage MSE,
batch-gradient Monte Carlo, crossover fidelities, optimal λ*(ρ),
heterogeneous fidelity, and an overfit-critic trap.*

## Mô hình

- Quỹ đạo dài `H=64`; bước `t` đóng góp thật `c_t ~ N(0,1)` vào return,
  cộng nhiễu outcome `ε ~ N(0,2²)`. Advantage thật `A_t = c_t`.
- Critic sai số `e_t` (`e_H=0`), fidelity `ρ = corr(V̂, V)` cho
  `σ_e² = σ_V²(1−ρ²)/ρ²`, mặc định `σ_V=3`.
- GAE: `δ_t = c_t + γe_{t+1} − e_t`, `Â_t(λ) = Σ (γλ)^l δ_{t+l}`.
  MSE advantage tính **chính xác** bằng dạng toàn phương của vector trọng
  số sai số (kiểm chứng chéo bằng Monte Carlo trong test).
- Gradient batch: `ĝ = mean Â_t·s_t` trên `N` episode; sai số critic ba
  cấu trúc xuyên episode — *random* (mới mỗi episode), *persistent* (cùng
  `e_t` mọi episode), *cluster* (dùng chung theo cụm trạng thái) — và
  score có thành phần hướng dùng chung theo trạng thái (`score_share`).

## Phát hiện chính (benchmark 12 bảng, ~22 giây)

1. **λ\* dịch về credit thô khi fidelity giảm**: λ\* = 0,13 ở ρ=0,99 →
   0,50 ở 0,9 → 0,83 ở 0,5 → 0,90 ở 0,3. Dưới ρ≈0,36 ngay cả λ\* tối ưu
   vẫn thua outcome-level không critic (MSE\*/outcome = 1,49 ở ρ=0,3);
   credit mịn λ=0 cần ρ>0,459 mới thắng outcome.
2. **Ngưỡng giao nhau theo λ có dạng chữ U**: ρ\* thấp nhất ≈0,362 tại
   λ=0,85, nhưng λ=1 lại cần ρ>0,471 — GAE(1) vẫn trừ baseline critic
   `e_t` nên không trùng credit outcome thật.
3. **Persistence trong quỹ đạo thì giúp, persistence xuyên batch thì hại.**
   Sai số AR(1) φ=0,9 trong một quỹ đạo giảm MSE λ=0 từ 10,11 (iid) xuống
   1,14 vì phép trừ `e_{t+1}−e_t` triệt tiêu phần chung; sai số hằng gần
   như biến mất (0,14). Nhưng ở mức gradient batch, sai số persistent/
   cluster nâng ngưỡng giao nhau λ=0 từ ρ\*=0,478 (random) lên
   **0,723/0,719** — cùng hướng và gần độ lớn bài báo công bố (0,39→0,77).
4. **Phạt persistence cần score dùng chung hướng**: nếu `score_share=0`
   (score mỗi episode độc lập hoàn toàn) ngưỡng persistent 0,459 ≈ random
   0,480 — sai số cố định vẫn được trung bình hoá bởi score ngẫu nhiên.
   Chỉ cần `score_share=0,02` ngưỡng đã nhảy lên 0,612; 0,25 → 0,905.
5. **Batch lớn nâng thanh cho sai số persistent, không nâng cho random**:
   N=8→512, ρ\* persistent 0,524→0,936 trong khi random đứng ~0,44–0,48.
   Tăng batch làm credit outcome (không critic) mạnh lên tương đối.
6. **Chân trời dài cần λ\* lớn hơn nhưng ngưỡng ρ\* gần như không đổi**
   (H=8→256: ρ\* 0,409→0,466, λ\* tại ρ=0,8: 0,24→0,80) khi `σ_V` tỉ lệ
   `√H`.
7. **λ thích ứng theo fidelity cục bộ chỉ lợi ~2%** (ρ trượt 0,95→0,4 dọc
   quỹ đạo: 17,76 vs 18,10 uniform tối ưu) — đường MSE theo λ khá phẳng
   quanh cực tiểu.
8. **Critic overfit là cái bẫy fidelity giả**: ghi nhớ κ=0,8 return huấn
   luyện cho σ_e biểu kiến 1,35 trong mẫu nhưng 7,77 trên quỹ đạo mới;
   MSE λ=0 nhảy 1,36 → 47,21 (gần mức outcome 67). Đo fidelity trong mẫu
   sẽ chọn λ quá mịn.
9. **Ước lượng sai ρ tốn vừa phải**: chọn λ cho ρ̂=0,95 khi ρ thật 0,5 tốn
   +24% MSE so oracle; chiều ngược (bi quan) chỉ +13% — thà đánh giá thấp
   fidelity còn hơn cao.

## Giới hạn

Đóng góp `c_t` và advantage thật được giả định biết để đo MSE; reward
quan sát được coi như không nhiễu theo bước nên credit chunk không critic
là oracle không công bằng và không đưa vào benchmark. `σ_V=3`,
`score_share=0,05` là thang chọn tay (đã quét độ nhạy ở bảng 6); số tuyệt
đối của ngưỡng phụ thuộc các thang này, hướng và cơ chế thì không. Chưa
có học critic thật, chưa có policy cập nhật vòng kín.

## Chạy

```bash
python3 -m unittest discover -s tests     # 17 test
python3 benchmarks/bench_fidelity_resolution.py
```

Chỉ cần `numpy`.
