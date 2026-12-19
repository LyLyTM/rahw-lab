# rahw-lab

Mô phỏng đồ chơi của **RAhW — randomized allocation and honest weighting**
cho bài toán gộp nhiều tập tin cậy ứng viên phụ thuộc thống kê, từ bài báo
*Weighted confidence set via randomized allocation and honest weighting*
(arXiv:2612.23955, nộp 15/12/2026).

> **English summary.** A pure-Python toy simulation of RAhW
> (arXiv:2612.23955): candidate confidence sets are subsets of a line of
> atoms, each atom gets a weighted vote `p_m`, and a *coupling* is any joint
> law of inclusion indicators with those marginals. Every coupling
> (common-threshold CT, weighted selector, independent, wrapped-interval,
> mixtures, anchored CT+) is represented exactly as a distribution over
> masks, so expected size, empty-set probability, boundary roughness and
> extent are computed without Monte Carlo; an LP oracle over the coupling
> polytope `Q(p)` (own two-phase simplex) gives the true optimum over
> *all* couplings. Findings: CT matches the LP optimum to ~1e-14 for every
> normalized submodular loss tested (boundary TV, extent, sqrt/log
> cardinality, components) but is far from optimal for non-submodular
> losses — parity and exact-cardinality losses have LP optimum 0 while CT
> pays ~0.50/0.09, and `(card-4)^2` costs CT 6.93 vs LP/wrapped 0.86,
> because nestedness concentrates shape but spreads cardinality. CT also
> attains the *largest* empty-set probability `1 - max p` (0.90 for 10
> disjoint equal-weight candidates) while wrapped-interval attains the
> lower bound `max(0, 1 - sum p)`; buying nonemptiness back costs excess
> star-TV 12x the Proposition-10 lower bound in our geometry. Anchored
> CT+ is cheap exactly when the top-vote set `T` is small (extra size
> `(1-vmax)|T|`, ratio 1.025 at vmax=0.95) and ruinous when candidates are
> disjoint (ratio = K, attaining the `1/vmax` bound). Honesty of the
> weights is the whole game: with miss=tiny-set candidates, dishonest
> Gibbs/naive-min on realized sizes drops exact coverage from 0.90 to
> `0.9^K` (0.43 at K=8), while honest weights keep 0.90 at every K.
> Gibbs vs argmin under noisy size estimates reproduces the paper's
> trade-off (argmin lower mean excess, Gibbs much lower SD/q95), and the
> Proposition-3 oracle bound is loose by ~8x at the paper's kappa=20
> while the Proposition-5 stability bound is nearly tight (ratio up to
> 0.95). End-to-end with five calibrated interval procedures, honest
> Gibbs-CT keeps coverage 0.904 at mean length 1.99 vs uniform-CT 3.54,
> level-corrected majority 3.77 at coverage 0.999 (positive dependence
> makes majority ultra-conservative), and GR-randomized 2.36.

## Bài báo nói gì

Cho `K` tập ứng viên `C_1..C_K` cùng phủ `theta` với xác suất `>= 1-alpha`,
phụ thuộc tùy ý. Với trọng số `w`, vote của điểm `y` là
`v(y) = sum_k w_k 1[y in C_k]`. RAhW gồm hai mảnh:

- **Honest weighting**: trọng số học từ dữ liệu độc lập với phần tạo tập
  ứng viên (ví dụ tách mẫu), nên mỗi ứng viên vẫn phủ `1-alpha` có điều
  kiện theo thông tin học trọng số. Trọng số Gibbs
  `w_k ~ pi_k exp(-xi * lhat_k)` theo kích thước kỳ vọng ước lượng: kích
  thước kỳ vọng của tập gộp vượt ứng viên nhỏ nhất tối đa
  `(log K)/xi + 2 delta` (Prop. 3), và ổn định
  `||w - w'||_1 <= xi ||lhat - lhat'||_inf` (Prop. 5).
- **Randomized allocation**: đưa mỗi điểm vào tập kết quả với xác suất
  đúng bằng vote của nó; cách *coupling* các quyết định giữa các điểm là
  tự do. Mọi coupling giữ coverage `1-alpha` và cùng kích thước kỳ vọng
  `sum_k w_k lambda(C_k)` (Prop. 1, Theorem 7).

Kết quả chính (số tác giả công bố): coupling ngưỡng chung
`C^CT = {y: v(y) > U}`, `U ~ Unif(0,1)`, là coupling duy nhất cực tiểu
kỳ vọng của **mọi** loss submodular đã chuẩn hoá cùng lúc (Theorem 9, qua
Lovász extension) — gồm độ thô biên và độ vươn xa (extent). Cái giá:
xác suất tập rỗng lớn nhất trong mọi coupling, `1 - max_y v(y)` (Prop. 8);
giảm xác suất rỗng ở marginal cố định buộc tăng độ thô (Prop. 10); biến
thể neo `C^CT+ = C^CT union T` (T = điểm vote cao nhất) không bao giờ rỗng
với giá kích thước kỳ vọng thêm `(1 - vmax) lambda(T)` (Prop. 11).
Coverage danh nghĩa là trung bình trên `U`: có điều kiện theo ngưỡng đã
rút `u`, bảo đảm xấu nhất chỉ còn `1 - alpha/(1-u)` (Prop. 2). Mô phỏng
của tác giả: tập ngắn hơn 11–51% so majority-vote/randomized merger đã
hiệu chỉnh mức; Gibbs ổn định hơn argmin nhưng mean size hơi lớn hơn.

## Mô phỏng này làm gì

- **Vũ trụ nguyên tử** trên đường thẳng; ứng viên là tập con nguyên tử.
  Mỗi coupling là phân phối chính xác trên mask `{0,1}^M` (CT theo
  breakpoint của vote, selector, independent, wrapped-interval theo thứ
  tự và thứ tự ngẫu nhiên, mixture, anchored CT+, majority, GR-randomized
  ngưỡng `1/2 + U/2`), nên mọi metric kỳ vọng tính chính xác, không
  Monte Carlo. Coupling independent ở `M` lớn dùng công thức giải tích
  chính xác (đối chiếu phân phối tường minh trong test).
- **LP oracle** trên coupling polytope `Q(p)` (simplex hai pha tự cài,
  không thư viện ngoài): giá trị tối ưu thật của `E[Psi(B)]` trên *mọi*
  coupling `p`-feasible, để kiểm chứng Theorem 9 và tìm nơi nó gãy.
- **Kịch bản coverage chính xác**: liệt kê toàn bộ trạng thái ứng viên
  (trọng số honest vs dishonest, majority trường hợp xấu nhất), và một
  mô phỏng đầu-cuối 5 thủ tục khoảng tin cậy hiệu chuẩn đúng 90%.

Lưu ý phạm vi: đây là đồ chơi nguyên tử rời rạc, không tái lập mô phỏng
conformal/dữ liệu thật của bài báo; Gaussian-copula và balanced coupling
của phụ lục bài báo không cài (wrapped-interval thứ tự ngẫu nhiên đóng vai
coupling trải đều, ghi rõ trong code).

## Phát hiện chính (benchmark 15 bảng, ~18 giây)

1. **Theorem 9 đúng tới sai số máy, và biên của nó sắc.** LP oracle khớp
   CT gap tối đa ~1e-14 cho 6 loss submodular (boundary TV, extent,
   sqrt/log cardinality, hit-set, components); independent/wrapped thua
   trung bình 0,07–2,33. Nhưng loss **không** submodular thì CT thua
   30/30 instance: parity và `card == 4` có tối ưu LP bằng 0 (luôn tồn
   tại coupling chẵn-lẻ cố định) trong khi CT trả 0,497/0,094;
   `(card-4)^2` CT trả 6,93 so LP 0,86 — và wrapped-interval *đạt* tối ưu
   LP ở đó vì nó cô đặc cardinality. Tính lồng nhau (nestedness) của CT
   tối ưu hình dạng nhưng trải rộng kích thước: SD kích thước CT luôn lớn
   nhất (bảng 1: 4,45 so selector 2,42, wrapped 0,49; bảng 13: SD 15,18
   khi tâm ứng viên trải rộng, trong khi extent CT giữ ~5,8 còn
   independent phình 15,81).
2. **Tập rỗng là giá thật, không phải chi tiết.** Ứng viên rời nhau trọng
   số đều: `P(rỗng, CT) = 1 - 1/K`, tới 0,90 ở K=10, trong khi
   wrapped/selector bằng 0 và independent chỉ 0,042. Vote thưa
   `sum p < 1` thì mọi coupling đều có thể rỗng, wrapped chạm cận dưới
   `1 - sum p`, CT vẫn gần 1. Mua lại tính không-rỗng bằng mixture
   CT→wrapped tốn excess star-TV gấp **12 lần** cận dưới Prop. 10
   (`2 x` mức giảm xác suất rỗng) trong hình học khoảng chồng chập —
   cận đúng nhưng rất lỏng khi nhiều nguyên tử cùng phải "phá lồng".
3. **CT+ rẻ hay đắt tùy `|T|`, không tùy `vmax` một mình.** Ứng viên rời
   nhau: tỉ lệ kích thước CT+/CT đúng bằng K, chạm cận `1/vmax` của
   Prop. 11. Lõi chung nhỏ (`|T|=2`, vmax=0,95): chỉ +2,5%. Có điểm gãy:
   khi trọng số ứng viên lệch lõi đạt 0,5, mọi nguyên tử cùng vote 0,5,
   `T` nuốt toàn vũ trụ và tỉ lệ nhảy 1,15 → 1,75.
4. **Honesty là toàn bộ cuộc chơi.** Ứng viên "trượt = tập tí hon, trúng
   = tập to": trọng số dishonest học từ kích thước đã thực hiện làm
   coverage chính xác rơi 0,90 → `0,9^K` (K=8: 0,43) cho cả naive-min lẫn
   Gibbs kappa=20; Gibbs kappa=2 mềm hơn vẫn chỉ 0,67. Trọng số honest
   (thông tin pilot độc lập) giữ đúng 0,90 mọi K. Kích thước nhỏ là tín
   hiệu của việc trượt — chọn theo nó là tự phá coverage.
5. **Gibbs vs argmin đúng dạng bài báo, kappa=20 của bài báo thiên về ổn
   định.** Gần hoà (Delta=0,03, B=25): argmin mean excess 0,0144 <
   Gibbs kappa=20 0,0423, nhưng SD 0,0192 > 0,0073 và q95 0,060 > 0,054.
   kappa=80 gần như thắng cả hai phía trong đồ chơi này (mean 0,0177,
   q95 0,043) — kappa tối ưu phụ thuộc thang nhiễu ước lượng, 20 không
   phải hằng số thần thánh. Cận oracle Prop. 3 lỏng ~8 lần ở kappa=20
   (bound 0,121, excess xấu nhất 0,014); cận ổn định Prop. 5 gần chặt
   (tỉ số tới 0,95), còn argmin nhảy L1 = 2,0 trước nhiễu 2e-9 tại điểm
   hoà.
6. **Majority vote trường hợp xấu nhất chạm đúng `1 - 2alpha`, và hiệu
   chỉnh mức đắt.** Cấu trúc đối xứng K=4, vote(theta)=1/2 với xác suất
   `2alpha`: majority và GR-randomized phủ đúng `1-2alpha`, CT phủ
   `1-alpha`. Hiệu chỉnh ứng viên xuống `alpha/2` phình kích thước
   x1,14–1,28 (alpha 0,05–0,20) trước khi gộp. Ngược lại khi ứng viên
   phụ thuộc dương mạnh (bảng 15), majority hiệu chỉnh phủ tới 0,999 với
   độ dài 3,77 — bảo thủ gấp đôi cần thiết — trong khi Gibbs-CT phủ
   0,904 độ dài 1,99, uniform-CT 3,54, GR-randomized 2,36.
7. **Coverage danh nghĩa là trung bình trên ngưỡng rút.** Trường hợp xấu
   nhất vote(theta) in {1/2, 1}: một nửa số lần rút `U` cho coverage có
   điều kiện 0,80 thay vì 0,90; cận `1 - alpha/(1-u)` của Prop. 2 chạm
   đúng tại u=1/2 nhưng lỏng dần sau đó. Ai báo cáo tập đã rút kèm
   coverage danh nghĩa mà không nhắc `U` là đang giấu một nửa phân phối.
8. **Tinh chế nguyên tử: CT bất biến, coupling khác tự phá hình dạng.**
   Chia mỗi nguyên tử thành 8: CT giữ nguyên mọi metric, independent
   N_bd 3,02 → 22,62, wrapped 4,20 → 35,00 (SD kích thước co lại tương
   ứng). Lựa chọn partition là lựa chọn coupling trá hình — trừ CT.

## Chạy

```bash
python3 -m unittest discover -s tests   # 17 test
python3 benchmarks/bench_rahw.py        # 15 bảng, ~18 giây
```

Không phụ thuộc thư viện ngoài (Python >= 3.10).
