# eeg_co_ban.py — đoán lớp ảnh (40 lớp) từ sóng não EEG (128 kênh x 220 mốc)
# Chạy trong thư mục code:  python eeg_co_ban.py train
#                           python eeg_co_ban.py check 5  (hoặc mã lớp n03452741)
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. ĐỌC DỮ LIỆU: bảng sóng + đáp án; chuẩn hoá theo tập train
def doc_du_lieu():
    d = np.load("../data/eeg_14_70.npz", allow_pickle=True)
    du = {k: d[k] for k in d.files}
    tb, dl = du["X_train"].mean(), du["X_train"].std()
    for ten in ["X_train", "X_val", "X_test"]:
        X = du[ten][:, 0].transpose(0, 2, 1)   # -> (mẫu, 220 mốc, 128 kênh)
        du[ten] = ((X - tb) / dl).astype("float32")
    return du

# 2. DỰNG MODEL: khuôn mẫu sóng trượt dọc thời gian tìm dấu hiệu,
#    thu nhỏ dần, nén thành 96 số, suy luận, ra 40 xác suất.
def dung_model():
    model = models.Sequential([
        layers.Input(shape=(220, 128)),
        layers.Conv1D(48, 5, padding="same", activation="relu"),
        layers.MaxPooling1D(2),                # 220 -> 110 mốc
        layers.Conv1D(96, 3, padding="same", activation="relu"),
        layers.MaxPooling1D(2),                # 110 -> 55 mốc
        layers.GlobalAveragePooling1D(),       # nén còn 96 số
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.35),                  # tắt 35% nơ-ron khi học, chống học vẹt
        layers.Dense(40, activation="softmax"),
    ])
    model.compile(optimizer="adam",            # tự sửa tham số khi đoán sai
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

# 3. DỊCH SÓNG KHI HỌC: xê dịch ±10 mốc, đáp án không đổi,
#    model học dấu hiệu thật thay vì nhớ vị trí. Val/test giữ nguyên.
def tao_du_lieu_hoc(X, y):
    while True:
        thu_tu = np.random.permutation(len(y))
        for i in range(0, len(y), 32):         # từng cụm 32 mẫu
            chi_so = thu_tu[i:i + 32]
            cum = X[chi_so].copy()
            for j in range(len(cum)):
                cum[j] = np.roll(cum[j], np.random.randint(-10, 11), axis=0)
            yield cum, y[chi_so]

# 4. HUẤN LUYỆN: tối đa 40 vòng, val không cải thiện 5 vòng thì dừng sớm
def huan_luyen():
    tf.keras.utils.set_random_seed(42)         # cố định ngẫu nhiên, chạy lại giống nhau
    np.random.seed(42)
    du, model = doc_du_lieu(), dung_model()
    model.summary()
    dung_som = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=5, restore_best_weights=True)
    lich_su = model.fit(tao_du_lieu_hoc(du["X_train"], du["y_train"]),
                        steps_per_epoch=int(np.ceil(len(du["y_train"]) / 32)),
                        validation_data=(du["X_val"], du["y_val"]),
                        epochs=40, callbacks=[dung_som])
    model.save("model_co_ban_v3.keras")
    np.savez("lich_su_hoc.npz", train=lich_su.history["accuracy"],
             val=lich_su.history["val_accuracy"])
    for ten in ["train", "val", "test"]:       # train cao hơn hẳn val = học vẹt
        _, acc = model.evaluate(du[f"X_{ten}"], du[f"y_{ten}"], verbose=0)
        print(f"Độ chính xác tập {ten}: {acc * 100:.2f}%")

# 5. KIỂM TRA: nhập số mẫu hoặc mã lớp, in top 5 + ĐÚNG/SAI
def kiem_tra(tham_so):
    du = doc_du_lieu()
    ma_lop = [str(m) for m in du["class_names"]]
    chi_so = (int(np.argmax(du["y_test"] == ma_lop.index(tham_so)))
              if tham_so in ma_lop else int(tham_so))
    model = tf.keras.models.load_model("model_co_ban_v3.keras")
    xac_suat = model.predict(du["X_test"][chi_so:chi_so + 1], verbose=0)[0]
    top5 = np.argsort(xac_suat)[::-1][:5]
    dap_an = int(du["y_test"][chi_so])
    print(f"\nMẫu {chi_so} — đáp án thật: {ma_lop[dap_an]}")
    for lop in top5:
        print(f"  {ma_lop[lop]} : {xac_suat[lop] * 100:.2f}%")
    print("KẾT QUẢ:", "ĐÚNG" if top5[0] == dap_an else "SAI")

if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] == "train":
        huan_luyen()
    elif len(sys.argv) >= 3 and sys.argv[1] == "check":
        kiem_tra(sys.argv[2])
