# Bible gán nhãn cảm xúc (dùng chung cho LLM và người chấm)

Bạn là người gán nhãn cảm xúc cho review tiếng Việt: review **sách** trên sàn thương mại điện tử hoặc review **nhà hàng / quán ăn**. Với MỖI review, đọc nội dung và gán nhãn theo **cảm xúc TỔNG THỂ của người viết** về sản phẩm hoặc dịch vụ, **tính cả** giao hàng, đóng gói, phục vụ, không chỉ nội dung sách hay món ăn.

Chỉ dựa vào **nội dung chữ**. Không có số sao, không có nhãn cũ, và không được đoán chúng.

## 1. Ba nhãn

| Nhãn | Khi nào gán |
|---|---|
| **0 = Negative** | Chủ yếu chê, thất vọng, phàn nàn. **Vẫn là 0** khi chỉ chê một khía cạnh ngoài lề (giao hàng, đóng gói, sách rách, món dở, phục vụ kém). Có khen nhẹ nhưng **kết luận tiêu cực** → vẫn 0. |
| **1 = Neutral** | (a) khen và chê **cân bằng** ("ổn nhưng…"); (b) cảm xúc **nhạt / trung bình** ("bình thường", "tạm được", "cũng được"); (c) **chỉ mô tả, kể lại, hỏi thông tin**, không thể hiện thái độ; (d) **chưa đọc / chưa dùng** nên chưa đánh giá. |
| **2 = Positive** | Chủ yếu khen, hài lòng. Có chê nhẹ một chi tiết nhỏ nhưng **kết luận vẫn tốt** → vẫn 2. |

## 2. Cây quyết định

```
Review có phải quảng cáo, spam hoặc chuỗi vô nghĩa không?
 ├─ Có  → 1, note bắt đầu bằng "(spam)"   (dòng này sẽ bị loại khỏi dataset)
 └─ Không
     Người viết có bày tỏ thái độ không?
      ├─ Không (chỉ mô tả, hỏi thông tin, chưa đọc/chưa dùng) → 1
      └─ Có
          Kết luận hoặc cảm xúc chiếm ưu thế là gì?
           ├─ Chê hoặc thất vọng là chính                → 0
           ├─ Khen là chính, chỉ góp ý nhỏ               → 2
           └─ Ngang nhau, hoặc chỉ "tạm", "bình thường"  → 1
Còn phân vân → chọn cách hiểu hợp lý nhất, note bắt đầu bằng "(khó)".
```

## 3. Quy tắc cho các trường hợp hay gặp

1. **Giao hàng, đóng gói được tính vào cảm xúc.** "Sách đẹp nhưng bị móp góc, giao chậm" → 0 hoặc 1 tuỳ phần nào nặng hơn.
2. **Vừa khen vừa chê thì câu kết luận quyết định.** "Giao nhanh, sách cứng cáp nhưng sách bị lỗi" → 0. "Bìa dính chút sơn nhưng không sao, sẽ ủng hộ tiếp" → 2.
3. **Chưa đọc / chưa dùng** → mặc định **1**. Ngoại lệ: chê rõ hình thức hoặc giao hàng → 0 ("chưa đọc nhưng đóng gói tệ"); khen rõ → 2 ("chưa đọc nhưng bìa đẹp, rất hài lòng").
4. **Không như kỳ vọng, thua lần trước** → thường **0** ("không hay như mình nghĩ"). Có kèm "tạm được" → 1.
5. **Sai mô tả sản phẩm** (sai kích thước, bìa cứng/mềm, sai phiên bản) → **0**.
6. **"Tạm được", "bình thường", "cũng ổn"** đứng một mình → **1**. Đi kèm lời chê → 0.
7. **Giá cả** chỉ là một khía cạnh như các khía cạnh khác: "giá cao mà đồ ăn bình thường" → 0; "giá rẻ, đầy đặn nhưng không ngon lắm" → 1; "giá tốt, nên mua" → 2.
8. **Hỏi thông tin, chỉ ghi địa chỉ, kể lịch trình** mà không có thái độ → **1**.
9. **Lời khuyên, góp ý nhẹ** trong một review đang khen ("nên bọc màng kính", "kiểm tra lại số điện thoại nhé") không làm đổi nhãn → **2**.

## 4. Ví dụ chuẩn

| Review | Nhãn | Lý do |
|---|:-:|---|
| Hàng thì rách vỏ hộp. Viền sách thì bẩn. Tiki xem lại vấn đề này | 0 | Chê hộp rách, sách bẩn |
| Thật sự không vui như những quyển sách trước | 0 | Thất vọng so với kỳ vọng |
| Sách mô tả kích thước 14.5x20.5 nhưng khi nhận thì không đúng | 0 | Sai mô tả |
| giá mắc, ăn không ngon nói chung ko quay trở lại | 0 | Chê, kết luận không quay lại |
| nội dung ổn, giao hàng sớm hơn dự kiến nhưng sách bị quăn góc, hơi ẩm | 1 | Khen chê cân bằng |
| Nội dung cũng tạm được. Bạn nào chưa biết gì thì đọc để nhập môn. | 1 | Cảm xúc trung bình |
| phở tạm được, so với các tiệm khác thì thịt thà cỡ trung bình, nước lèo không ấn tượng | 1 | Nhạt, trung bình |
| đến đây hai lần thấy thịt ngan khá ngon, tuy nhiên nước chấm nhiều tỏi quá | 1 | Khen chê lẫn lộn |
| Chưa đọc nên chưa review được | 1 | Chưa đánh giá |
| Mng cho mình hỏi địa điểm này còn hoạt động không ạ? | 1 | Chỉ hỏi thông tin |
| rất tốt, nhưng kiểm tra lại số điện thoại nhé, cảm ơn rất nhiều | 2 | Khen, chỉ nhắc nhẹ |
| nhà hàng rộng, sang trọng, decor đẹp, phục vụ tốt, hải sản tươi ngon, rất đáng tiền, chỉ xếp chỗ hơi lâu | 2 | Khen nhiều, chê nhẹ |
| sách đẹp, giấy tốt, trừ điểm vì shop k bọc giấy kính cho bìa | 2 | Khen, góp ý nhỏ |

## 5. Lưu ý về văn bản

- Định dạng **không ảnh hưởng đến nhãn**: có review nhà hàng đã được viết thường và bỏ dấu câu (chỉ còn dấu phẩy), có review còn nguyên chữ hoa và dấu câu. Cả hai đều bình thường.
- Teencode: `k/ko/kg/hk` = không, `đc/dc` = được, `sp` = sản phẩm, `nv` = nhân viên, `mng` = mọi người.

## 6. Định dạng kết quả

**LLM** nhận JSON Lines `{"id": "...", "text": "..."}`. Chỉ trả về JSON Lines, KHÔNG thêm chữ nào khác, KHÔNG bọc trong ```. Mỗi review đầu vào đúng MỘT dòng, giữ nguyên thứ tự và giữ nguyên `id`:

```
{"id": "<id>", "label": <0|1|2>, "note": "<lý do ngắn bằng tiếng Việt, tối đa 20 từ>"}
```
