# 10 ảnh đã lọc theo mức cải thiện của Bridge

Các ảnh được chọn qua so sánh trực tiếp mask Degraded và Bridge, không chỉ dựa vào mask Bridge có đẹp hay không. Cảnh số 1–5 lấy từ kết quả GPU đã lưu; cảnh 6–10 được chạy trên Mac M3 Pro (MPS). Một ảnh đối chiếu giữa Mac và Space cho mask trùng từng pixel, nhưng điều này không bảo đảm mọi phép chạy trên hai thiết bị luôn trùng hoàn toàn.

Các ảnh được thu nhỏ về cạnh dài tối đa 256 px trước khi chạy. Mask chỉ là dự đoán, không có ground truth phân đoạn để khẳng định độ chính xác. Các ví dụ này được chọn có chủ đích để cho thấy khác biệt, không đại diện cho hiệu quả trung bình của model.

Dữ liệu gốc: [AllWeather](https://huggingface.co/datasets/lime-j/AllWeather) (học thuật/giáo dục phi thương mại; quyền ảnh thuộc tác giả) và [RealIR-Bench](https://huggingface.co/datasets/RealRestorer/RealIR-Bench) (kiểm tra điều kiện sử dụng của từng nguồn ảnh).

## 01 — Hai người giữa tuyết
- Mask đầu vào bị phân mảnh; Bridge nhận diện hai người cùng lớp.
- Tệp đầu vào: `examples/01_input.png`
- Tên trong nguồn: `beautiful_smile_00030.jpg`
- Nguồn: https://huggingface.co/datasets/lime-j/AllWeather/blob/main/test/Snow100K-L.zip
- Chạy bằng: GPU Space, lưu từ lượt trước
- SHA-256: `9291bdd1c2e77a463200ce89ac3f216129ad2478fde7f82ba160b8ff6c15efad`
- IoU tham khảo với dự đoán của cùng bộ phân đoạn trên ảnh sạch (không phải nhãn chuẩn): Degraded 0.320; TaskTok 0.659; Bridge 0.874.

## 02 — Ô tô qua kính đọng mưa
- Đầu vào không nhận ra xe rõ; Bridge tạo vùng xe rõ hơn.
- Tệp đầu vào: `examples/02_input.png`
- Tên trong nguồn: `33.png`
- Nguồn: https://huggingface.co/datasets/lime-j/AllWeather/blob/main/test/RainDrop-test_a.zip
- Chạy bằng: GPU Space, lưu từ lượt trước
- SHA-256: `666b170c3cbb7eba0fb7a681343d0fe555860ea64f08d765301549c235cf630d`
- IoU tham khảo với dự đoán của cùng bộ phân đoạn trên ảnh sạch (không phải nhãn chuẩn): Degraded 0.000; TaskTok 0.747; Bridge 0.659.

## 03 — Ô tô mờ chuyển động
- Đầu vào chỉ nhận một phần xe; Bridge cho vùng xe lớn hơn.
- Tệp đầu vào: `examples/03_input.png`
- Tên trong nguồn: `Blur/blur_0029.png`
- Nguồn: https://kkimgs.yisou.com/ims?kt=url&at=ori&key=aHR0cHM6Ly9kMDAucGFpeGluLmNvbS90aHVtYnMvMjcyNjczNS8zMjQyMzk2OS9zdGFmZl8xMDI0LmpwZw==&sign=yx:y8HSNLjII3eJPLnaHR9id_HRJAY=&tv=0_0
- Chạy bằng: GPU Space, lưu từ lượt trước
- SHA-256: `8404f4fbeb02ada96fd9bec8a7899abe0718bcadccbbea39bce252a8379a746c`

## 04 — Người đi bộ trong ảnh mờ
- Mask đầu vào gần như trống; Bridge phát hiện hai vùng người nhỏ.
- Tệp đầu vào: `examples/04_input.png`
- Tên trong nguồn: `Blur/blur_0033.png`
- Nguồn: https://kkimgs.yisou.com/ims?kt=url&at=ori&key=aHR0cHM6Ly9vc3MtcDU2LnhwY2Nkbi5jb20vcHJvZC9mb290YWdlL3B2LzhZS0VFRU0tMS5qcGc=&sign=yx:EFqJRCsQvw4ZIQ5ODaZe9kHtz9Q=&tv=0_0
- Chạy bằng: GPU Space, lưu từ lượt trước
- SHA-256: `954b8cc9ce1ea0f217747e634e325e5684b1ed1ea728d556ea92cd2843302bc9`

## 05 — Người cầm ô dưới mưa
- Đầu vào nhận sai lớp ở một vùng; Bridge nhận ra vùng người rõ hơn.
- Tệp đầu vào: `examples/05_input.png`
- Tên trong nguồn: `Rain/rain_0023.png`
- Nguồn: https://kkimgs.yisou.com/ims?kt=url&at=ori&key=aHR0cHM6Ly9pbWFnZS45Z2FtZS5jbi8yMDE2LzEyLzI3LzE1NDQ3NTMxLmpwZWc=&sign=yx:n7vb-520njJt-cK6C7BIEOhkAv4=&tv=0_0
- Chạy bằng: GPU Space, lưu từ lượt trước
- SHA-256: `f5024755696f3f2950eb766504e02ac4e3c798290dd48a0180c07c34aeaab5f4`

## 06 — Chân dung đen trắng bị nhiễu
- Đầu vào nhận sai hoặc bỏ sót; Bridge tạo vùng người.
- Tệp đầu vào: `examples/06_input.png`
- Tên trong nguồn: `Noise/noise_0028.png`
- Nguồn: https://kkimgs.yisou.com/ims?kt=url&at=ori&key=aHR0cDovL3NhZmUtaW1nLnhoc2Nkbi5jb20vYncxLzkzYjE5MGEzLTNkOTMtNGU0My1hNjEzLWYwNTQxOWFhZWU0MD9pbWFnZVZpZXcyLzIvdy8xMDgwL2Zvcm1hdC9qcGc=&sign=yx:s8j10nXzsst9gWD0yULyy9xk9Rg=&tv=0_0
- Chạy bằng: Mac M3 Pro, PyTorch MPS
- SHA-256: `42e71098ed10b5460b339614c8f5b09acb7bdfe81ef310eec8c5da45cc81e942`

## 07 — Chân dung nhiễu hạt
- Mask đầu vào rời rạc; Bridge tạo vùng người lớn hơn.
- Tệp đầu vào: `examples/07_input.png`
- Tên trong nguồn: `Noise/noise_0024.png`
- Nguồn: https://kkimgs.yisou.com/ims?kt=url&at=ori&key=aHR0cHM6Ly9pbWcuemNvb2wuY24vY29tbXVuaXR5LzAxODAzNTVkZmNhYzNhYTgwMTIwYTg5NThkMzZmYy5qcGdAMTI4MHdfMWxfMm9fMTAwc2guanBn&sign=yx:Eq1hbw5ZOCLxUl6kVZw9PEhNN7s=&tv=0_0
- Chạy bằng: Mac M3 Pro, PyTorch MPS
- SHA-256: `5ab9222a84d35b204a6fcf6b2a088a476feff7a6eddac700366d68fd4e80e510`

## 08 — Chân dung qua kính phản chiếu
- Đầu vào hầu như không nhận ra người; Bridge tạo vùng người.
- Tệp đầu vào: `examples/08_input.png`
- Tên trong nguồn: `Reflection/reflection_0001.png`
- Nguồn: https://kkimgs.yisou.com/ims?kt=url&at=ori&key=aHR0cHM6Ly9zZjMtdHRjZG4tdG9zLnBzdGF0cC5jb20vaW1nLzE2YzYwMDA2MGY2MmU5ZWNmMmU5fmNzLmpwZWc=&sign=yx:3D7Yyvz-l-ljlqg9jb0jUXYxrUI=&tv=0_0
- Chạy bằng: Mac M3 Pro, PyTorch MPS
- SHA-256: `62c6fe4777bd6b3be1e259951c5541c8a5eb41d8c1d19945d70148aa762c7d9c`

## 09 — Người phía sau cửa kính
- Đầu vào chủ yếu nhận vùng đầu; Bridge có thêm vùng thân.
- Tệp đầu vào: `examples/09_input.png`
- Tên trong nguồn: `Reflection/reflection_0026.png`
- Nguồn: https://gimg2.baidu.com/image_search/src=http%3A%2F%2Fci.xiaohongshu.com%2F795c7b3c-d11e-365e-8652-205c1b1e09f8%3FimageView2%2F2%2Fw%2F1080%2Fformat%2Fjpg&refer=http%3A%2F%2Fci.xiaohongshu.com&app=2002&size=f9999,10000&q=a80&n=0&g=0n&fmt=auto?sec=1757729382&t=abf57349f50448e892eba6325d53639d
- Chạy bằng: Mac M3 Pro, PyTorch MPS
- SHA-256: `ceaa9aae630e6d744055e077723005719c2967abf6e7de429cf2f25f7f01c433`

## 10 — Người qua kính bị phản chiếu
- Đầu vào có vùng rỗng; Bridge tạo vùng người liền hơn.
- Tệp đầu vào: `examples/10_input.png`
- Tên trong nguồn: `Reflection/reflection_0029.png`
- Nguồn: https://gimg2.baidu.com/image_search/src=http%3A%2F%2Fimage109.360doc.com%2FDownloadImg%2F2018%2F01%2F1711%2F122126672_1_20180117115758530&refer=http%3A%2F%2Fimage109.360doc.com&app=2002&size=f9999,10000&q=a80&n=0&g=0n&fmt=auto?sec=1757729521&t=c8ceaec0d914ce6680ee4d9cfcdfa201
- Chạy bằng: Mac M3 Pro, PyTorch MPS
- SHA-256: `1183571a4b76184b7ccb642332f84802a33284a4b9c659d48204d06421457dbd`
