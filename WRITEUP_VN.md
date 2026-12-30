# CASMI 2026 — Bài Học Lần Đầu Thi Kaggle: Tin Vào Notebook Public Điểm Cao, Đánh Rơi 2 Bản Huy Chương Đồng (`0.375` & `0.378`) Và Cú Shake-Up `0.532 -> 0.370`


---


## 1. Lời mở đầu — Nói thật từ một người lần đầu đi thi giải lớn
Chào mọi người, đây là **lần đầu tiên** mình tham gia một cuộc thi Kaggle có quy mô và độ khó khoa học lớn như **Enveda CASMI 2026 - Molecule ID From Mass Spectra** (hơn 7,400 đội tham gia). Mình là sinh viên, không có cụm GPU mạnh hay kinh phí lớn, nên gần như toàn bộ quá trình thi đều xoay xở trên máy cá nhân kết hợp 30 giờ GPU miễn phí mỗi tuần của Kaggle và sự hỗ trợ của AI Agent.

Nói thật lòng, lúc kết quả Private LB được xác thực xong, mình **tiếc đến thắt ruột**: mình đã chạy ra tới **2 phiên bản tự thiết kế đạt vùng Huy chương Đồng** (`Plan H2` đạt **`0.375`** và `Plan R2` đạt **`0.378`**, trong khi ngưỡng Huy chương Đồng chỉ cần **`> 0.374`**), nhưng cuối cùng lại **không chọn 2 bản đó** làm Final Submission. Hai bản mình chọn chỉ dừng ở **`0.370`** — rơi chung vào bức tường gần 800 đội dùng notebook public `0.532`.

Mình viết lại bài này **không phải để khoe huy chương** (vì thực tế mình đã tự tay đánh mất nó ở bước chọn bài), mà để ghi lại thật trung thực toàn bộ trải nghiệm, mô hình đã dùng, các thí nghiệm đúng lẫn sai, và đặc biệt là **cái giá phải trả khi lần đầu đi thi mà quá tin vào những notebook public có điểm Public LB cao mà không nghĩ sâu đến hậu quả**.

---

## 2. Hành trình của mình & cái bẫy mình không thấy từ đầu
Cuộc thi yêu cầu dự đoán tối đa 25 cấu trúc phân tử (`SMILES`) từ phổ khối tandem MS/MS, chấm theo **`MRR@25`** trên khóa tautomer-canonical InChIKey-14. Điểm đặc biệt là **Public LB chỉ chấm trên ~31% tập test (~124 phân tử)**, còn **69% (~276 phân tử)** ẩn hoàn toàn đến phút chót.

- **Giai đoạn đầu:** Mình bắt đầu khá bài bản, tự chạy từng pha thử nghiệm từ mức `0.490` lên `0.500`.
- **Bước ngoặt (cũng là lúc bắt đầu sa vào bẫy):** Khi thấy trên bảng xếp hạng các notebook public tăng điểm rất nhanh (`0.526 -> 0.531 -> 0.532`), còn Top 1 Public nhảy tới `0.56 -> 0.59`, tâm lý lần đầu thi của mình bị cuốn theo điểm số Public. Mình chuyển sang lấy nền chuỗi public **`0.531` -> `0.532`** để tìm cách tối ưu và nâng cấp thêm, với suy nghĩ khá đơn giản lúc đó là *"nền này điểm Public cao sẵn rồi, mình nâng thêm trên nền này là chắc ăn giữ được vùng huy chương"*.
- **Vấn đề lúc đó mình không lường hết:** Toàn bộ chuỗi public `0.532` (mà sau này có tới **797 đội** đứng trùng đúng 1 điểm `0.532 -> 0.370`) thực chất đã bị tối ưu cộng dồn quá kỹ theo Public LB, dựa rất nặng vào **PubChem popularity prior** (ưu tiên phân tử phổ biến) và **khóa cứng Rank 1 (`KEEP1 = True`)**. Đến khi mở 69% Private LB — nơi phần lớn là các phân tử khó, ít phổ biến hoặc hoàn toàn mới — cả khối public sập thẳng một mạch từ `0.532` xuống `0.370` (`-0.162`).

---

## 3. Kiến trúc nền tảng & các mô hình mình đã sử dụng (nói rõ phần kế thừa và phần tự làm)

Để minh bạch, phần nền tảng của mình kế thừa từ chuỗi notebook public sạch luật (không dính NIST: `EXTLIB_NIST_CLEAN = True`, `ENABLE_EXTLIB2 = False`), sau đó mình xây thêm các nhánh cải tiến và bộ benchmark riêng:

### A. Nền tảng chuỗi public `0.531` / `0.532` (26 datasets công khai)
1. **Tầng tạo ứng viên & đối chiếu phổ (Engine 1 + ExtLib + FPNet + PubChem + Analog):**
   - Đối chiếu phổ trực tiếp (GNPS/MassBank/Enveda sạch NIST), dự đoán fingerprint bằng FPNet, kết hợp PubChem popularity prior và tìm láng giềng phổ (*analog channel*).
2. **Kênh dẫn xuất tự nhiên ảo (`VT0` + `AGREE`):**
   - Duyệt 47.7 triệu dẫn xuất tự nhiên 1 bước, xếp hạng bằng xác suất tự nhiên (`vt_lp_e1.npy`), bằng chứng phổ chất mẹ (`parent_spectrum`), và 3 scorer nhẹ (`v2`, `x1full`, `ours_bundle`), sau đó gộp vào danh sách (`kmax=1`, `fill=[3,8]`).
3. **Tầng hội đồng vật lý – thần kinh (`e160` 6-Paradigm + `STRAT` + `c2a`):**
   - Gồm 6 mô hình: **V10-FwdFrag (2-seed)**, **V9-FwdFrag**, **V7-CrossPhys (CP)**, **V11-IsomerCross (2-seed)**, **ICEBERG 2.1**, **GLACIER H1N1**.
   - `STRAT` giữ riêng nhóm `weak` (`restpos`); `c2a` cho phép lật Rank 1 có chọn lọc trên tối đa `cap=15` phân tử ICE-blind (chủ yếu chế độ âm) khi cả 4/4 model `V10/V9/CP/V11` đồng thuận trên cùng công thức phân tử (đây là bản `0.531`).
4. **Tầng `12-Arch KEEP1=True` (`0.532`):**
   - Kết hợp thêm **8 kiến trúc của `cosmorin`** (`EM-FPFormer`, `SpecConvResNet`, `CrossAttn-SpecMol v3`, `IsoSet-CrossAttn v2`, `MolGraph-2D v2`, `AtomPeak-Bridge v1`, `FragDiff-EMFormer v2`, `FragDiff-Bridge v1`) với 4P (`V10/V9/CP/V11`) bằng Hybrid Z-RRF (`w_log=0.31`, `alpha_jn=0.45`, `rrf_alpha=0.25`) — **nhưng khóa cứng Rank 1 (`KEEP1 = True`)**, chỉ sắp xếp lại từ Rank 2 đến Rank 25.

### B. Những phần mình tự thiết kế, triển khai và kiểm thử thêm
1. **Tối ưu thời gian chạy (`Plan A` — Fast Full-Budget):**
   - Notebook `0.532` gốc chạy trên Kaggle mất gần sát trần **8.5–9 tiếng**, rất dễ bị cắt cụt budget hoặc quá giờ. Mình lọc trước đúng nhóm `notrestpos` trước khi chạy `VT0` (`vt_runner.py`), giúp **tiết kiệm ~45–60 phút CPU** mà giữ nguyên kết quả 100%, chừa đủ thời gian cho các thử nghiệm phía sau.
2. **Tự xây bộ Debug Benchmark 622 phân tử trên Kaggle GPU (`casmi26-debug-benchmark-timstof`):**
   - Do mỗi lần submit lên Kaggle mất gần 9 tiếng mà không biết rõ bên trong đúng sai chỗ nào, mình tự dựng một notebook chấm offline (chạy ~34.5 phút, tốn 0 lượt submit) đo toàn bộ **16 mô hình thật** (`8 cosmorin` + `V10/V9/CP/V11` + `ICEBERG` + `GLACIER` + `DreaMS`) trên 4 tập:
     - `REM` (`structure_removed_from_pool`, 211 phân tử `timsTOF` thật từ `enveda-np-examples`)
     - `INPOOL` (220 phân tử)
     - `SAME_FORMULA` (91 phân tử `timsTOF` thật)
     - `OOD_MB` (100 phân tử MassBank hoàn toàn không trùng Enveda/GNPS)
3. **Các nhánh cải tiến chính đã triển khai & chạy thật trên Kaggle:**
   - **`Plan H2` (Tri-Family Rank-1 Swap — phá khóa `KEEP1=True` siêu chặt, `CAP=8`):** Giữ nguyên nền `0.532`, thêm lớp lật Rank 1 chỉ khi cả 3 họ mô hình cùng đồng thuận cực mạnh (`>=7/8 cosmorin` với `dz>=0.80`, `>=3/4 jn4` với `dz>=0.45`, `ICE/GL` đều không âm, `dz_12>=0.90`, loại trừ `lib>=0.80`, `ExtLib` và `c2a`).
   - **`Plan R2` (Calibrated 12-Arch Rank-1 Swap trên `nonweak`, `CAP=12`):** Phá khóa `KEEP1=True` chỉ trên nhóm `nonweak & lib<0.80` (không đụng nhóm `weak`), chia 3 nhánh: nhánh 1 (chế độ âm cùng công thức), nhánh 2 (chế độ kép cùng công thức), nhánh 3 (khác công thức trong Ranks 2–5 kèm cổng khối lượng chính xác `timsTOF` `|ppm - (-1.5)| <= 4.0`).
   - **`Plan D1` & `Plan D2` (Tích hợp `DreaMS` MassSpecGym 231k phổ):** Dùng embedding phổ tự giám sát DreaMS để cứu các ca Class 1 bị sót do khác thiết bị (`sim>=0.80, ppm<=12`, đo được precision `92.2%–95.5%` trên `enveda-np-examples`).
   - **Các nhánh thử nghiệm thất bại (Negative Results):**
     - `Plan H1` (`14-Arch KEEP1`): nhồi thêm `ICE/GL` vào Cell 41 -> pha loãng, tụt xuống `0.531` Public.
     - `Plan R1` (Mở rộng ứng viên ngoài Top-25 cho `weak`): Debug Benchmark chỉ ra `0/211` đáp án thật nằm ở R26–60 -> tụt `0.527` Public.
     - `Plan V1` & `Plan V2` (Chấm lại Top-40 ứng viên ảo `VT0` bằng `V9/V10` ± `8-cosmorin`): làm nhiễu prior hợp chất tự nhiên `vt_lp_e1` của kênh ảo -> tụt nặng `0.512` (V1) và `0.527` (V2 dù đã khóa cứng Rank 1).
     - `Plan C2-Cap25`: nới trần `c2a` từ `15 -> 25` + giảm `alpha_jn=0.25` -> tụt `0.530` Public.

---

## 4. Kết quả đối chứng & cú đánh rơi Huy chương Đồng đau nhất

Khi bảng xếp hạng Private LB được xác thực xong (ngưỡng **Huy chương Đồng > `0.374`**), mình thực sự sốc khi nhìn lại 3 con số này đặt cạnh nhau:

| Phiên bản | Cơ chế đối với Rank 1 | Public LB (31%) | **Private LB (69%)** | Chọn Final? |
| :--- | :--- | :---: | :---: | :---: |
| **`Plan A`** (`0.531` tinh khiết) | Khóa cứng Rank 1 (không có `cosmorin`) | `0.531` | **`0.370`** | Có chọn |
| **`Plan D2`** (`0.532` + `DreaMS 0.80`) | Giữ `KEEP1 = True` (chỉ cứu Class 1) | `0.532` | **`0.370`** | Có chọn |
| **`Plan H2`** (Tri-Family Rank-1 Swap, `CAP=8`) | **Phá khóa `KEEP1` bảo thủ** | **`0.532`** | **`0.375`** *(+0.005 — vùng Đồng!)* | **Không chọn** |
| **`Plan R2`** (Nonweak 12-Arch Swap, `CAP=12`) | **Phá khóa `KEEP1` mạnh hơn trên `nonweak`** | `0.530` | **`0.378`** *(+0.008 — vùng Đồng!)* | **Không chọn** |

*(Các bản thử nghiệm khác như `Plan H1`, `H3`, `R1`, `V1`, `V2`, `C2-Cap25` đều đạt Public `0.512–0.531` và mình không chọn.)*

Nhìn vào đường cong tăng đều **`0.370 -> 0.375 -> 0.378`**, mình nhận ra nó **không hề là ăn may**:
- Càng dám gỡ bỏ khóa cứng `KEEP1=True` (bớt phụ thuộc vào Rank 1 nặng *PubChem popularity*) để tin vào hội đồng đa kiến trúc (`12-Arch` / `14-Arch`), điểm trên **69% Private LB** càng tăng đều đặn — **ngược chiều hoàn toàn với Public LB (`0.532 -> 0.532 -> 0.530`)**!
- Đáng nói nhất là trong chính **Debug Benchmark Report 6** của mình trước ngày đóng giải:
  - Trên tập `enveda-np-examples REM`: lật Rank 1 bị báo **`0.0%` precision (`0 đúng / 24 sai`)** -> khiến mình sợ và gạch tên cả `H2` lẫn `R2`!
  - Trên tập **`OOD_MB` (không có bias độ phổ biến)**: lật Rank 1 đạt tới **`89%–94%` precision (`+15` ca thắng ròng)** -> nhưng lúc đó mình lại xem nhẹ kết quả này vì nghĩ `enveda-np-examples` mới giống `timsTOF` thật hơn!
- Mãi đến khi đọc lại cảnh báo về *popularity prior* (trên `enveda-np-examples`, chỉ cần xếp theo độ phổ biến PubChem là Rank 1 đã đúng tới ~67%, trong khi trên phân tử mới chưa có phổ công khai thì gần như 0%) và thấy Private LB sập từ `0.53` về `0.37`, mọi thứ mới vỡ òa: **Tập `REM` của `enveda-np-examples` đã lừa mình, còn tập `OOD_MB` mới là thứ phản ánh đúng độ khó thật của 69% Private LB!**

---

## 5. Nhìn thẳng vào 4 sai lầm của bản thân trong lần đầu thi

Mình ghi lại thẳng thắn để tự nhắc mình ở những giải sau:

1. **Quá tin vào notebook public điểm cao mà không lường hậu quả:** Thấy điểm `0.532` cao và đứng vùng huy chương trên Public LB, mình dành quá nhiều thời gian xoay quanh việc tinh chỉnh trên nền `0.532`, không nghĩ rằng một chuỗi tối ưu qua hàng chục vòng trên Public 31% có thể bị overfit nặng tới mức cả 797 đội cùng rơi `-0.162` trên Private.
2. **Đánh giá sai nguồn tín hiệu CV (`REM` vs `OOD_MB`):** Mình đã xây được bộ Debug Benchmark nhưng lại tin vào tập `enveda-np-examples REM` (bị dính bẫy *PubChem popularity*) và bỏ qua tín hiệu thắng áp đảo `89%–94%` của `12-Arch Rank-1 Swap` trên `OOD_MB`.
3. **Chọn 2 Final Submissions cùng một giả định:** Kaggle cho chọn 2 bài và lấy `max(Sub 1, Sub 2)`. Đáng lẽ mình phải chọn **1 bài thủ giữ `KEEP1=True` (`Plan D2 0.532`) + 1 bài công phá `KEEP1` (`Plan H2 0.532` hoặc `Plan R2 0.530`)** để phòng ngừa *shake-up*. Đằng này mình lại chọn cả 2 bài đều giữ `KEEP1=True` (`Plan D2` + `Plan A`), nên khi Private LB lệch phân phối thì cả 2 bài cùng rơi về `0.370`.
4. **Vòng lặp thử nghiệm quá chậm:** Vì chạy phụ thuộc hoàn toàn vào việc tải `.ipynb` lên Kaggle chờ 9 tiếng mỗi lần, tốc độ học và kiểm chứng ý tưởng bị kéo chậm lại rất nhiều thay vì xây một tập *offline eval* sạch, chạy nhanh từ tuần đầu tiên.

---

## 6. Những bài học lớn nhất mình rút ra sau cuộc thi

Dù đánh rơi huy chương đồng ngay sát vạch đích theo cách khá đau, cuộc thi đầu tiên này lại dạy mình những thứ đáng giá hơn nhiều:

1. **Nguyên lý > Điểm Public LB:** Public LB nhỏ (~31%) rất dễ lừa người mới. Sau giải, nhìn Top 1 Private (`0.509` Private, nhảy từ hạng #2,453 ở `0.529` Public, trong khi Top 1 Public `0.595` tụt về `0.386`) càng thấm sâu hơn: các luật cứng (*rank-1 lock*, *popularity prior*, *cosine shield*) giúp Public đẹp nhưng cực kỳ mong manh khi gặp dữ liệu mới (*distribution shift*).
2. **Luôn tách sạch OOD Eval không có *shortcut bias*:** Trong mọi bài toán ML/DL (từ hóa học, ảnh y tế đến âm thanh), phải cảnh giác với *shortcut learning* và chỉ tin vào bộ validation đã loại sạch *leakage* lẫn thiên kiến phổ biến.
3. **2 Final Submissions phải thực sự đối nghịch giả thuyết:** Một bài an toàn theo xu hướng hiện tại + một bài mạnh trên OOD / dám phá bỏ giả định của đám đông.
4. **Học cách làm chủ AI Agent:** AI Agent giúp mình viết code, kiểm thử và dựng benchmark rất nhanh, nhưng **con người phải là người giữ kỷ luật khoa học** — không để bị cuốn vào việc đắp thêm mẹo vặt tăng `0.001` Public LB, và luôn yêu cầu kiểm chứng trên dữ liệu OOD sạch.

Cảm ơn cộng đồng Kaggle và ban tổ chức Enveda vì một bài toán khoa học cực kỳ thú vị (và một cú shake-up nhớ đời cho lần đầu đi thi của mình!). Hẹn gặp lại mọi người ở cuộc thi tiếp theo với một cái đầu lạnh hơn và một bộ OOD CV sạch hơn!
